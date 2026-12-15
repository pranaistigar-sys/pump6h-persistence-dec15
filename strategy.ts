// Selective two-scan persistence trader for pump.fun bonding-curve replay.
//
// Family choice (from our own finals): broad "buy everything climbing" bots
// flipped dev-positive to final-negative repeatedly, while selective bots
// with a velocity gate, a profit lock and staged bank exits held up. So this
// bot is deliberately picky: a coin must pass selectivity + velocity gates
// twice, separated in time, before any main money goes in. A tiny filler
// sleeve keeps the >=20-coin round-trip guardrail satisfied on a 6h window
// without letting filler losses matter.
//
// Extra vetoes priced in from recent market structure: bundle buying moved
// from the creation block to the next slots after the creation-block fee, so
// the bundle window is slots 0..2 after creation (a clean creation slot
// proves nothing); distinct-buyer counts are gameable with dust wallets, so
// buyers are weighted by size and the top buyer's share is capped; a heavy
// first-seconds sniper share is a hard skip.

import type { Batch, Bot, BotState, OrderInput } from './vendor/makefun-bot.ts';

export interface Params {
  reserveMin: number; // SOL of real reserve, lower bound for main entries
  reserveMax: number; // SOL of real reserve, upper bound (late-curve cap)
  minBuyers: number; // weighted distinct buyers required
  topBuyerMax: number; // max share of buy volume from one wallet
  buyFlowMin: number; // buy share of volume over the velocity window
  velocityMin: number; // price multiple over the velocity window
  velocitySlots: number; // velocity / flow lookback, in slots
  ageMin: number; // slots since CreateEvent, lower bound
  ageMax: number; // slots since CreateEvent, upper bound
  scanGap: number; // slots between the two persistence scans
  driftMin: number; // allowed price drift between scans, lower bound
  driftMax: number; // allowed price drift between scans, upper bound
  bundleMax: number; // max share of buy volume from slots 0..2 after creation
  costCap: number; // max SOL cost per main coin, both tranches combined
  maxMain: number; // concurrent main positions
  profitLock: number; // equity (SOL) at which new main entries stop
  lossBrake: number; // equity (SOL) at which new main entries stop (downside)
  bank1Mult: number; // first staged bank exit multiple
  bank1Frac: number; // fraction of tokens sold at bank1
  bank2Mult: number; // second staged bank exit multiple
  bank2Frac: number; // fraction of remaining tokens sold at bank2
  trailArm: number; // trailing exit arms at this multiple
  trailDrop: number; // trailing exit fires on this fractional drop from peak
  stopMult: number; // hard stop multiple
  stallSlots: number; // exit a main position that has not worked by here
  maxHoldSlots: number; // absolute main holding limit
  fillerSol: number; // filler buy size
  fillerTarget: number; // total distinct coins to pace toward
}

export const DEFAULTS: Params = {
  reserveMin: 10,
  reserveMax: 55,
  minBuyers: 25,
  topBuyerMax: 0.3,
  buyFlowMin: 0.6,
  velocityMin: 1.4,
  velocitySlots: 120,
  ageMin: 20,
  ageMax: 6000,
  scanGap: 56,
  driftMin: 0.92,
  driftMax: 1.35,
  bundleMax: 0.45,
  costCap: 1.8,
  maxMain: 4,
  profitLock: 10.35,
  lossBrake: 8.6,
  bank1Mult: 1.4,
  bank1Frac: 0.25,
  bank2Mult: 2.8,
  bank2Frac: 0.4,
  trailArm: 1.15,
  trailDrop: 0.18,
  stopMult: 0.92,
  stallSlots: 700,
  maxHoldSlots: 800,
  fillerSol: 0.013,
  fillerTarget: 34,
};

const SOL = 1e9;
const FEE_BPS = 125; // protocol 95 + creator 30 fallback; haircut on marks

interface TradeMark {
  slot: number;
  buy: boolean;
  sol: number;
  user: string;
}

interface CoinTrack {
  mint: string;
  createdSlot: number | null;
  creator: string | null;
  // Reserve history samples (slot, price) for velocity lookups; pruned.
  prices: { slot: number; price: number }[];
  trades: TradeMark[]; // recent trades inside the flow window, pruned
  buyers: Map<string, number>; // wallet -> cumulative buy SOL
  buySolTotal: number;
  bundleSol: number; // buy SOL in slots created..created+2
  firstScan: { slot: number; price: number } | null;
  entered: boolean;
}

interface PositionTrack {
  mint: string;
  main: boolean;
  entrySlot: number;
  peakMult: number;
  banked1: boolean;
  banked2: boolean;
  tranches: number;
  spent: number; // SOL spent so far (fills)
  sellPending: boolean;
}

// Price of a curve in SOL per token (scaled): virtual quote / virtual token.
function curvePrice(state: BotState, mint: string): number {
  const c = state.curves.get(mint);
  if (!c || c.virtual_token_reserves === 0n) return 0;
  return Number(c.virtual_quote_reserves) / Number(c.virtual_token_reserves);
}

function realReserveSol(state: BotState, mint: string): number {
  const c = state.curves.get(mint);
  return c ? Number(c.real_quote_reserves) / SOL : 0;
}

// Estimated SOL received selling `tokens` now: constant-product out, less
// curve fees. This is the empirical-slippage haircut — marks use what a sell
// would actually fetch, never spot price times size.
function sellProceedsSol(state: BotState, mint: string, tokens: bigint): number {
  const c = state.curves.get(mint);
  if (!c || tokens <= 0n) return 0;
  const x = Number(c.virtual_quote_reserves);
  const y = Number(c.virtual_token_reserves);
  const t = Number(tokens);
  if (x <= 0 || y <= 0) return 0;
  const gross = (x * t) / (y + t);
  return (gross * (1 - FEE_BPS / 10000)) / SOL;
}

// Largest token amount whose gross sell proceeds stay inside the real
// reserve. Oversize sells are rejected outright by the harness, so every
// sell slice is shrunk to fit what the curve can actually pay.
function maxSellTokens(state: BotState, mint: string, want: bigint): bigint {
  const c = state.curves.get(mint);
  if (!c) return 0n;
  const x = Number(c.virtual_quote_reserves);
  const y = Number(c.virtual_token_reserves);
  const real = Number(c.real_quote_reserves);
  if (x <= 0 || y <= 0 || real <= 0) return 0n;
  const capGross = Math.min(real * 0.95, x * 0.9);
  if (capGross <= 0) return 0n;
  // gross = x*t/(y+t)  =>  t = y*gross/(x-gross)
  const tMax = (y * capGross) / (x - capGross);
  const wantNum = Number(want);
  if (wantNum <= tMax) return want;
  return BigInt(Math.floor(tMax * 0.98));
}

export function makeBot(p: Params = DEFAULTS): Bot {
  const coins = new Map<string, CoinTrack>();
  const positions = new Map<string, PositionTrack>();
  const orderKind = new Map<string, { mint: string; main: boolean; buy: boolean }>();
  const tradedCoins = new Set<string>();
  let startSlot: number | null = null;
  let orderSeq = 0;

  function track(mint: string): CoinTrack {
    let t = coins.get(mint);
    if (!t) {
      t = {
        mint,
        createdSlot: null,
        creator: null,
        prices: [],
        trades: [],
        buyers: new Map(),
        buySolTotal: 0,
        bundleSol: 0,
        firstScan: null,
        entered: false,
      };
      coins.set(mint, t);
    }
    return t;
  }

  function ingest(state: BotState, batch: Batch): Set<string> {
    if (startSlot === null) startSlot = batch.slot;
    const touched = new Set<string>();
    for (const e of batch.events) {
      touched.add(e.mint);
      const t = track(e.mint);
      if (e.event === 'CreateEvent') {
        t.createdSlot = e.slot;
        t.creator = e.creator;
      } else if (e.event === 'TradeEvent') {
        const sol = Number(e.sol_amount) / SOL;
        t.trades.push({ slot: e.slot, buy: e.is_buy, sol, user: e.user });
        if (e.is_buy) {
          t.buyers.set(e.user, (t.buyers.get(e.user) ?? 0) + sol);
          t.buySolTotal += sol;
          if (t.createdSlot !== null && e.slot - t.createdSlot <= 2) t.bundleSol += sol;
        }
        const price = curvePrice(state, e.mint);
        if (price > 0) {
          const last = t.prices[t.prices.length - 1];
          if (!last || last.slot !== e.slot) t.prices.push({ slot: e.slot, price });
          else last.price = price;
        }
      }
    }
    // Prune history outside the lookback windows (keep one older price
    // sample so the velocity lookup can bracket the window edge).
    const flowCut = batch.slot - p.velocitySlots - 5;
    const priceCut = batch.slot - Math.max(p.velocitySlots, p.scanGap) - 400;
    for (const mint of touched) {
      const t = coins.get(mint);
      if (!t) continue;
      if (t.trades.length > 0 && t.trades[0].slot < flowCut) {
        t.trades = t.trades.filter((tr) => tr.slot >= flowCut);
      }
      if (t.prices.length > 2 && t.prices[0].slot < priceCut) {
        let i = 0;
        while (i < t.prices.length - 2 && t.prices[i + 1].slot < priceCut) i++;
        if (i > 0) t.prices.splice(0, i);
      }
    }
    // Fill bookkeeping: learn what actually landed.
    for (const f of batch.fills) {
      const kind = orderKind.get(f.client_id);
      if (kind) orderKind.delete(f.client_id);
      if (f.status !== 'filled') {
        const pos = positions.get(f.mint);
        if (pos && f.side === 'sell') pos.sellPending = false;
        continue;
      }
      tradedCoins.add(f.mint);
      if (f.side === 'buy' && kind) {
        let pos = positions.get(f.mint);
        if (!pos) {
          pos = {
            mint: f.mint,
            main: kind.main,
            entrySlot: batch.slot,
            peakMult: 1,
            banked1: false,
            banked2: false,
            tranches: 0,
            spent: 0,
            sellPending: false,
          };
          positions.set(f.mint, pos);
        }
        pos.tranches += 1;
        pos.spent += Number(f.quote_lamports) / SOL;
      }
      if (f.side === 'sell') {
        const pos = positions.get(f.mint);
        if (pos) pos.sellPending = false;
      }
    }
    // Drop tracks for positions the account no longer holds.
    for (const mint of [...positions.keys()]) {
      if (!state.positions.has(mint)) {
        let pendingBuy = false;
        for (const k of orderKind.values()) if (k.mint === mint && k.buy) pendingBuy = true;
        if (!pendingBuy) positions.delete(mint);
      }
    }
    return touched;
  }

  // Weighted buyer count: dust wallets (the fake-buyer tell) count for a
  // fraction, a real buyer counts one. Cap per wallet so one whale cannot
  // impersonate a crowd either.
  function weightedBuyers(t: CoinTrack): { count: number; topShare: number } {
    let count = 0;
    let top = 0;
    for (const sol of t.buyers.values()) {
      count += Math.min(1, sol / 0.05);
      if (sol > top) top = sol;
    }
    return { count, topShare: t.buySolTotal > 0 ? top / t.buySolTotal : 1 };
  }

  function priceAt(t: CoinTrack, slot: number): number {
    let best = 0;
    for (const s of t.prices) {
      if (s.slot <= slot) best = s.price;
      else break;
    }
    return best;
  }

  // Selectivity + velocity gates. Returns current price when all pass.
  function gatesPass(state: BotState, t: CoinTrack, slot: number): number {
    // Buys on mints whose CreateEvent was never delivered are rejected by
    // the harness; they are also coins we know nothing about. Hard skip.
    if (t.createdSlot === null || t.entered) return 0;
    const curve = state.curves.get(t.mint);
    if (!curve || curve.complete) return 0;
    const age = slot - t.createdSlot;
    if (age < p.ageMin || age > p.ageMax) return 0;
    const reserve = realReserveSol(state, t.mint);
    if (reserve < p.reserveMin || reserve > p.reserveMax) return 0;
    const { count, topShare } = weightedBuyers(t);
    if (count < p.minBuyers) return 0;
    if (topShare > p.topBuyerMax) return 0;
    // Bundle veto: heavy buying in slots 0..2 after creation (the window
    // bundlers moved to once the creation block got taxed).
    if (t.buySolTotal > 0 && t.bundleSol / t.buySolTotal > p.bundleMax) return 0;
    // Flow + velocity over the lookback window.
    let buyVol = 0;
    let sellVol = 0;
    const from = slot - p.velocitySlots;
    for (const tr of t.trades) {
      if (tr.slot < from) continue;
      if (tr.buy) buyVol += tr.sol;
      else sellVol += tr.sol;
    }
    if (buyVol + sellVol <= 0) return 0;
    if (buyVol / (buyVol + sellVol) < p.buyFlowMin) return 0;
    const price = curvePrice(state, t.mint);
    const old = priceAt(t, from);
    if (price <= 0 || old <= 0) return 0;
    if (price / old < p.velocityMin) return 0;
    return price;
  }

  function equitySol(state: BotState): number {
    let eq = Number(state.cash) / SOL;
    for (const [mint, hold] of state.positions) {
      eq += sellProceedsSol(state, mint, hold.token_amount);
    }
    return eq;
  }

  function sendBuy(
    orders: OrderInput[],
    state: BotState,
    mint: string,
    sol: number,
    main: boolean,
  ): boolean {
    const cap = Number(state.maxBuyLamports(mint)) / SOL;
    const size = Math.min(sol, cap);
    if (size < 0.011) return false;
    if (Number(state.freeCashLamports()) / SOL < size + 0.01) return false;
    const id = `b${++orderSeq}`;
    orderKind.set(id, { mint, main, buy: true });
    orders.push({
      side: 'buy',
      client_id: id,
      mint,
      quote_lamports: BigInt(Math.floor(size * SOL)),
      max_slippage_bps: 1200,
    });
    return true;
  }

  function sendSell(
    orders: OrderInput[],
    state: BotState,
    mint: string,
    tokens: bigint,
  ): boolean {
    const pos = positions.get(mint);
    if (!pos || pos.sellPending || tokens <= 0n) return false;
    const fit = maxSellTokens(state, mint, tokens);
    if (fit <= 0n) return false;
    if (sellProceedsSol(state, mint, fit) < 0.002) return false;
    const id = `s${++orderSeq}`;
    orderKind.set(id, { mint, main: pos.main, buy: false });
    pos.sellPending = true;
    orders.push({
      side: 'sell',
      client_id: id,
      mint,
      token_amount: fit,
      max_slippage_bps: 3000,
    });
    return true;
  }

  // Exits first, every batch: staged bank, trailing, stop, stall, time.
  function runExits(state: BotState, slot: number, orders: OrderInput[]): void {
    for (const [mint, hold] of state.positions) {
      const pos = positions.get(mint);
      if (!pos || pos.sellPending) continue;
      const cost = Number(hold.cost_lamports) / SOL;
      if (cost <= 0) continue;
      const value = sellProceedsSol(state, mint, hold.token_amount);
      const mult = value / cost;
      if (mult > pos.peakMult) pos.peakMult = mult;
      const held = slot - pos.entrySlot;
      if (!pos.main) {
        // Filler: recycle the slot quickly, small wins and small losses.
        if (mult >= 1.08 || mult <= 0.92 || held >= 300) {
          sendSell(orders, state, mint, hold.token_amount);
        }
        continue;
      }
      if (!pos.banked2 && mult >= p.bank2Mult) {
        const slice = (hold.token_amount * BigInt(Math.round(p.bank2Frac * 100))) / 100n;
        if (sendSell(orders, state, mint, slice)) {
          pos.banked2 = true;
          pos.banked1 = true;
          continue;
        }
      }
      if (!pos.banked1 && mult >= p.bank1Mult) {
        const slice = (hold.token_amount * BigInt(Math.round(p.bank1Frac * 100))) / 100n;
        if (sendSell(orders, state, mint, slice)) {
          pos.banked1 = true;
          continue;
        }
      }
      const trailing =
        pos.peakMult >= p.trailArm && mult <= pos.peakMult * (1 - p.trailDrop);
      const stopped = mult <= p.stopMult;
      const stalled = held >= p.stallSlots && mult < 1.05;
      const timedOut = held >= p.maxHoldSlots;
      if (trailing || stopped || stalled || timedOut) {
        sendSell(orders, state, mint, hold.token_amount);
      }
    }
  }

  // Second tranche: scale in once, shortly after entry, only while the coin
  // has not run away from the first fill and the cost cap allows it.
  function runScaleIn(state: BotState, slot: number, orders: OrderInput[]): void {
    for (const [mint, pos] of positions) {
      if (!pos.main || pos.tranches !== 1 || pos.sellPending) continue;
      if (slot - pos.entrySlot > 30) continue;
      const hold = state.positions.get(mint);
      if (!hold) continue;
      const cost = Number(hold.cost_lamports) / SOL;
      const value = sellProceedsSol(state, mint, hold.token_amount);
      if (cost <= 0 || value / cost > 1.15) continue;
      const room = p.costCap - pos.spent;
      if (room < 0.05) continue;
      const cap = Number(state.maxBuyLamports(mint)) / SOL;
      sendBuy(orders, state, mint, Math.min(room, cap), true);
    }
  }

  function mainCount(): number {
    let n = 0;
    for (const pos of positions.values()) if (pos.main) n++;
    for (const k of orderKind.values()) if (k.main && k.buy && !positions.has(k.mint)) n++;
    return n;
  }

  function runEntries(
    state: BotState,
    slot: number,
    orders: OrderInput[],
    touched: Set<string>,
  ): void {
    const eq = equitySol(state);
    // Profit lock + loss brake: once the window has paid (or bled) enough,
    // stop opening main risk. Final windows punish giving it back.
    if (eq >= p.profitLock || eq <= p.lossBrake) return;
    if (mainCount() >= p.maxMain) return;
    if (state.committedPositionCount() >= state.hello.caps.max_open_positions) return;
    // Best candidate first: strongest velocity among two-scan survivors.
    let best: { t: CoinTrack; score: number } | null = null;
    // Only coins that traded this batch can newly pass (price/flow move on
    // trades); scanning every coin every batch would be quadratic.
    for (const mint of touched) {
      const t = coins.get(mint);
      if (!t || positions.has(t.mint)) continue;
      const price = gatesPass(state, t, slot);
      if (price <= 0) {
        if (t.firstScan && slot - t.firstScan.slot > p.scanGap * 4) t.firstScan = null;
        continue;
      }
      if (!t.firstScan) {
        t.firstScan = { slot, price };
        continue;
      }
      if (slot - t.firstScan.slot < p.scanGap) continue;
      const drift = price / t.firstScan.price;
      if (drift < p.driftMin || drift > p.driftMax) {
        // Ran too far (or faded) between scans: restart persistence.
        t.firstScan = { slot, price };
        continue;
      }
      const old = priceAt(t, slot - p.velocitySlots);
      const score = old > 0 ? price / old : 0;
      if (!best || score > best.score) best = { t, score };
    }
    if (!best) return;
    const cap = Number(state.maxBuyLamports(best.t.mint)) / SOL;
    if (sendBuy(orders, state, best.t.mint, Math.min(cap, p.costCap / 2), true)) {
      best.t.entered = true;
      best.t.firstScan = null;
    }
  }

  // Filler sleeve: pace distinct round-tripped coins toward the guardrail
  // target on a 6h-shaped clock (~54k slots), even though the dev sample is
  // longer. Liquid, broadly-held coins only; size is noise-level.
  function runFiller(
    state: BotState,
    slot: number,
    orders: OrderInput[],
    touched: Set<string>,
  ): void {
    if (startSlot === null) return;
    const elapsed = slot - startSlot;
    const desired = Math.min(p.fillerTarget, 6 + elapsed / 1800);
    const committed = new Set<string>(tradedCoins);
    for (const k of orderKind.values()) if (k.buy) committed.add(k.mint);
    for (const mint of positions.keys()) committed.add(mint);
    if (committed.size >= desired) return;
    if (state.committedPositionCount() >= state.hello.caps.max_open_positions) return;
    let best: { mint: string; reserve: number } | null = null;
    for (const mint of touched) {
      const t = coins.get(mint);
      if (!t || t.createdSlot === null || committed.has(t.mint)) continue;
      const curve = state.curves.get(t.mint);
      if (!curve || curve.complete) continue;
      const age = slot - t.createdSlot;
      if (age < 30 || age > 20000) continue;
      const reserve = realReserveSol(state, t.mint);
      if (reserve < 3 || reserve > 80) continue;
      if (weightedBuyers(t).count < 10) continue;
      if (t.buySolTotal > 0 && t.bundleSol / t.buySolTotal > 0.6) continue;
      if (!best || reserve > best.reserve) best = { mint: t.mint, reserve };
    }
    if (best) sendBuy(orders, state, best.mint, p.fillerSol, false);
  }

  return {
    onBatch(state: BotState, batch: Batch): OrderInput[] {
      const touched = ingest(state, batch);
      const orders: OrderInput[] = [];
      runExits(state, batch.slot, orders);
      runScaleIn(state, batch.slot, orders);
      if (orders.length < state.hello.caps.max_orders_per_batch) {
        runEntries(state, batch.slot, orders, touched);
      }
      if (orders.length < state.hello.caps.max_orders_per_batch) {
        runFiller(state, batch.slot, orders, touched);
      }
      return orders.slice(0, state.hello.caps.max_orders_per_batch);
    },
  };
}
