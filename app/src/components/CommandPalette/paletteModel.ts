import type { LucideIcon } from 'lucide-react';
import { rankItems, type Searchable } from '@/lib/utils/fuzzy';

export type PaletteGroupId = 'actions' | 'goTo' | 'voices' | 'dubs' | 'takes';

/** Groups in the order they appear in the palette. */
export const PALETTE_GROUPS: readonly PaletteGroupId[] = ['actions', 'goTo', 'voices', 'dubs', 'takes'];

export interface PaletteItem extends Searchable {
  id: string;
  group: PaletteGroupId;
  icon?: LucideIcon;
  /** Short text on the right, e.g. a take's age or a route's section. */
  hint?: string;
  /** Keycaps on the right for items that have a shortcut. */
  keycaps?: readonly string[];
  /** Runs the item. The palette closes first. */
  run: () => void;
  /** The item moves focus itself, so the palette must not hand focus back. */
  movesFocus?: boolean;
}

export interface PaletteSection {
  group: PaletteGroupId;
  items: PaletteItem[];
}

/** How many entries a group shows, with and without a query. */
const LIMITS: Record<PaletteGroupId, { idle: number; typing: number }> = {
  actions: { idle: Infinity, typing: Infinity },
  goTo: { idle: Infinity, typing: Infinity },
  voices: { idle: 5, typing: 8 },
  dubs: { idle: 3, typing: 6 },
  takes: { idle: 5, typing: 6 },
};

/** Rank the items for a query and split them into the palette's groups, dropping empty groups. */
export function buildSections(query: string, items: readonly PaletteItem[]): PaletteSection[] {
  const typing = query.trim().length > 0;
  const sections: PaletteSection[] = [];
  for (const group of PALETTE_GROUPS) {
    const limit = typing ? LIMITS[group].typing : LIMITS[group].idle;
    const ranked = rankItems(
      query,
      items.filter((item) => item.group === group),
    ).slice(0, limit);
    if (ranked.length > 0) sections.push({ group, items: ranked });
  }
  return sections;
}

/** Items in the order the arrow keys walk them. */
export function flattenSections(sections: readonly PaletteSection[]): PaletteItem[] {
  return sections.flatMap((section) => section.items);
}
