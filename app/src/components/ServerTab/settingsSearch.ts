import { textContainsQuery } from '@/lib/utils/fuzzy';

/**
 * Should a settings row show for a query? A row shows when its own text
 * matches, or when the heading of the section it sits in does, so searching
 * for a section name keeps the whole section.
 */
export function settingRowMatches(query: string, rowText: string, sectionHeadText = ''): boolean {
  return textContainsQuery(query, rowText) || textContainsQuery(query, sectionHeadText);
}

const ROW = '[data-setting-row]';
const SECTION = '[data-setting-section]';
const SECTION_HEAD = '[data-setting-section-head]';
const HIDDEN_ATTR = 'data-search-hidden';

function setVisible(element: HTMLElement, visible: boolean) {
  if (visible) {
    element.style.display = '';
    element.removeAttribute(HIDDEN_ATTR);
  } else {
    element.style.display = 'none';
    element.setAttribute(HIDDEN_ATTR, '');
  }
}

function filterContainer(container: HTMLElement, query: string): number {
  let visible = 0;

  for (const child of Array.from(container.children) as HTMLElement[]) {
    if (child.matches(ROW)) {
      const show = settingRowMatches(query, child.textContent ?? '');
      setVisible(child, show);
      if (show) visible += 1;
    } else if (child.matches(SECTION)) {
      const head = child.querySelector<HTMLElement>(SECTION_HEAD)?.textContent ?? '';
      const rows = Array.from(child.querySelectorAll<HTMLElement>(ROW));
      let shown = 0;
      for (const row of rows) {
        const show = settingRowMatches(query, row.textContent ?? '', head);
        setVisible(row, show);
        if (show) shown += 1;
      }
      // A section with no rows of its own is a heading plus free content.
      const show = rows.length === 0 ? textContainsQuery(query, child.textContent ?? '') : shown > 0;
      setVisible(child, show);
      if (show) visible += Math.max(shown, 1);
    } else if (child.querySelector(`${ROW}, ${SECTION}`)) {
      const shown = filterContainer(child, query);
      setVisible(child, shown > 0);
      visible += shown;
    } else {
      // Cards, links and other free content: shown when their text matches.
      const show = textContainsQuery(query, child.textContent ?? '');
      setVisible(child, show);
      if (show) visible += 1;
    }
  }

  return visible;
}

/**
 * Filter what a settings page renders under `root` to a query by toggling
 * display, and return how many rows or blocks are left. Pages build their
 * rows with SettingSection and SettingRow, which carry the data attributes
 * read here, so a page is searchable without listing its rows anywhere. Any
 * other block on the page stays only while its own text matches.
 */
export function filterSettingsDom(root: HTMLElement, query: string): number {
  for (const hidden of Array.from(root.querySelectorAll<HTMLElement>(`[${HIDDEN_ATTR}]`))) {
    setVisible(hidden, true);
  }
  if (query.trim().length === 0) return 1;
  return filterContainer(root, query);
}
