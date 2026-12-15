// Entrypoint: hand the persistence-lock strategy to the replay shim.
import { runBot } from './vendor/makefun-bot.ts';
import { makeBot } from './strategy.ts';

await runBot(makeBot());
