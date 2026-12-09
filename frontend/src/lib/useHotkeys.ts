import { useEffect } from "react";

type Handler = (event: KeyboardEvent) => void;

/** Global key handling that stays out of the way while someone is typing. */
export function useHotkeys(handler: Handler): void {
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      const typing =
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target?.isContentEditable === true;
      // Escape and the palette shortcut still work inside a field; nothing
      // else does, or typing "e" in a search box would navigate away.
      const always = event.key === "Escape" || (event.key === "k" && (event.metaKey || event.ctrlKey));
      if (typing && !always) return;
      handler(event);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [handler]);
}
