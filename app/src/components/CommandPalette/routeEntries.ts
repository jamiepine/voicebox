import type { LucideIcon } from 'lucide-react';

/**
 * What a route says about itself to the command palette. Declared once on the
 * route as `staticData: { command: { ... } }`. A route with no `command`
 * still shows up in the palette under a label made from its path, so a new
 * route is reachable the moment it is added to the router.
 */
export interface RouteCommandMeta {
  /** i18n key for the label. Falls back to a label made from the path. */
  labelKey?: string;
  /** Extra words that should find this route. */
  keywords?: readonly string[];
  icon?: LucideIcon;
  /** Leave the route out of the palette (redirects, internal screens). */
  hidden?: boolean;
  /** The route only works in the desktop app. */
  tauriOnly?: boolean;
}

declare module '@tanstack/react-router' {
  interface StaticDataRouteOption {
    command?: RouteCommandMeta;
  }
}

/** The slice of a TanStack route the palette reads. */
export interface RouteLike {
  id: string;
  fullPath: string;
  options: { staticData?: { command?: RouteCommandMeta } };
  children?: unknown;
  parentRoute?: RouteLike;
}

export interface RouteEntry {
  id: string;
  /** Path to navigate to, without a trailing slash. */
  path: string;
  labelKey?: string;
  /** Label to use when there is no i18n key. */
  fallbackLabel: string;
  /** Label of the layout route this one lives under, e.g. Settings. */
  parentLabelKey?: string;
  parentFallbackLabel?: string;
  keywords: readonly string[];
  icon?: LucideIcon;
  tauriOnly: boolean;
}

function titleCase(segment: string): string {
  return segment
    .split(/[-_\s]+/)
    .filter(Boolean)
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(' ');
}

export function pathLabel(path: string): string {
  const segments = path.split('/').filter(Boolean);
  if (segments.length === 0) return 'Home';
  return titleCase(segments[segments.length - 1]);
}

function trimPath(path: string): string {
  return path.length > 1 ? path.replace(/\/+$/, '') : path;
}

/**
 * Turn the router's routes into palette entries. Layout routes (those with
 * children) are skipped because their children are the destinations, and
 * routes with path params are skipped because they cannot be opened without
 * a value.
 */
export function collectRouteEntries(routes: readonly RouteLike[]): RouteEntry[] {
  const entries: RouteEntry[] = [];
  const seen = new Set<string>();

  for (const route of routes) {
    if (route.id === '__root__') continue;
    const children = route.children;
    if (
      Array.isArray(children) ? children.length > 0 : !!children && Object.keys(children).length > 0
    ) {
      continue;
    }
    const command = route.options.staticData?.command;
    if (command?.hidden) continue;

    const path = trimPath(route.fullPath);
    if (path.includes('$') || path.includes('*') || seen.has(path)) continue;
    seen.add(path);

    const parent =
      route.parentRoute && route.parentRoute.id !== '__root__' ? route.parentRoute : undefined;
    const parentCommand = parent?.options.staticData?.command;

    entries.push({
      id: route.id,
      path,
      labelKey: command?.labelKey,
      fallbackLabel: pathLabel(path),
      parentLabelKey: parentCommand?.labelKey,
      parentFallbackLabel: parent ? pathLabel(trimPath(parent.fullPath)) : undefined,
      keywords: command?.keywords ?? [],
      icon: command?.icon,
      tauriOnly: !!command?.tauriOnly,
    });
  }

  return entries;
}
