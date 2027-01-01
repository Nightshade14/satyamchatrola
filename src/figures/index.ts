import { attention } from './attention';
import { overload } from './overload';
import { scorecard } from './scorecard';
import { serving } from './serving';

export const figures = { attention, overload, scorecard, serving };
export type FigureName = keyof typeof figures;
