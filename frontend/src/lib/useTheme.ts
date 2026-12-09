import { useCallback, useEffect, useState } from "react";

export type Theme = "dark" | "paper";

const KEY = "signallake.theme";

/** Theme is a choice, remembered. The OS preference seeds it and never
 *  overrides a choice already made. */
export function useTheme(): [Theme, () => void] {
  const [theme, setTheme] = useState<Theme>(() => {
    const stored = window.localStorage.getItem(KEY);
    if (stored === "dark" || stored === "paper") return stored;
    return window.matchMedia("(prefers-color-scheme: light)").matches
      ? "paper"
      : "dark";
  });

  useEffect(() => {
    document.documentElement.dataset["theme"] = theme;
    window.localStorage.setItem(KEY, theme);
  }, [theme]);

  const toggle = useCallback(
    () => setTheme((current) => (current === "dark" ? "paper" : "dark")),
    [],
  );
  return [theme, toggle];
}
