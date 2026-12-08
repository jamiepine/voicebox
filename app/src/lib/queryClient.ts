import { focusManager, QueryClient } from '@tanstack/react-query';

/**
 * Shared QueryClient instance used across the app.
 *
 * Extracted into its own module so it can be imported from
 * both the React bootstrap (main.tsx) and non-React code (stores, utilities)
 * without pulling in ReactDOM or other bootstrap side effects. Its only side
 * effect is the focus listener below.
 */
export const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 1000 * 60 * 5, // 5 minutes
      gcTime: 1000 * 60 * 10, // 10 minutes (formerly cacheTime)
      retry: 1,
      refetchOnWindowFocus: false,
      // The backend is a local sidecar (127.0.0.1), reachable without a
      // network. TanStack Query's default 'online' mode pauses fetches and
      // mutations while navigator.onLine is false, which left Generate
      // spinning forever with Wi-Fi off (#1085).
      networkMode: 'always',
    },
    mutations: {
      networkMode: 'always',
    },
  },
});

// TanStack Query only watches visibilitychange, which a desktop webview doesn't
// fire when the user switches apps. Track window focus and blur too, so queries
// that opt into refetchOnWindowFocus refresh when the user comes back.
focusManager.setEventListener((setFocused) => {
  if (typeof window === 'undefined') return;
  const onVisibility = () => setFocused(document.visibilityState === 'visible');
  const onFocus = () => setFocused(true);
  const onBlur = () => setFocused(false);
  document.addEventListener('visibilitychange', onVisibility);
  window.addEventListener('focus', onFocus);
  window.addEventListener('blur', onBlur);
  return () => {
    document.removeEventListener('visibilitychange', onVisibility);
    window.removeEventListener('focus', onFocus);
    window.removeEventListener('blur', onBlur);
  };
});
