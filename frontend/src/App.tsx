import { useCallback, useEffect, useMemo, useState } from "react";
import {
  configuredBase,
  fetchLive,
  rememberBase,
  snapshotDataset,
} from "./api/client";
import type { Dataset } from "./api/types";
import { CommandPalette } from "./components/CommandPalette";
import type { Destination } from "./components/CommandPalette";
import { Shell } from "./components/Shell";
import type { ViewDef } from "./components/Shell";
import { Entities } from "./views/Entities";
import { EntityDetail } from "./views/EntityDetail";
import { Erasure } from "./views/Erasure";
import { Evidence } from "./views/Evidence";
import { Overview } from "./views/Overview";
import { Queues } from "./views/Queues";
import { useHotkeys } from "./lib/useHotkeys";
import { useTheme } from "./lib/useTheme";

const VIEWS: ViewDef[] = [
  { view: "overview", label: "Overview", hint: "score, freshness, planted cases", key: "1" },
  { view: "entities", label: "Entities", hint: "the resolved register", key: "2" },
  { view: "evidence", label: "Evidence", hint: "every scored pair, in bits", key: "3" },
  { view: "queues", label: "Queues", hint: "needs a human, needs re-verifying", key: "4" },
  { view: "erasure", label: "Erasure", hint: "Article 17, propagated", key: "5" },
];

/** The route lives in the hash, so a view and an entity are linkable and
 *  the back button does what it should without a router dependency. */
function readRoute(): { view: string; entity: string | null } {
  const raw = window.location.hash.replace(/^#\/?/, "");
  const [view = "overview", id] = raw.split("/");
  if (view === "entity" && id) return { view: "entities", entity: decodeURIComponent(id) };
  return { view: VIEWS.some((v) => v.view === view) ? view : "overview", entity: null };
}

export function App() {
  const [data, setData] = useState<Dataset>(() => snapshotDataset());
  const [route, setRoute] = useState(readRoute);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [apiBase, setApiBase] = useState(configuredBase);
  const [refreshing, setRefreshing] = useState(false);
  const [theme, toggleTheme] = useTheme();

  useEffect(() => {
    const onHash = () => setRoute(readRoute());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const go = useCallback((view: string, entity?: string) => {
    window.location.hash = entity ? `/entity/${encodeURIComponent(entity)}` : `/${view}`;
    // Set directly as well: assigning an identical hash fires no event, so
    // re-selecting the current view would otherwise do nothing.
    setRoute({ view, entity: entity ?? null });
  }, []);

  // Live data, attempted after the snapshot has already painted.
  useEffect(() => {
    if (!apiBase) {
      setData(snapshotDataset());
      return;
    }
    const controller = new AbortController();
    setRefreshing(true);
    fetchLive(apiBase, controller.signal)
      .then((live) => setData(live))
      .catch((error: unknown) => {
        if (controller.signal.aborted) return;
        setData(snapshotDataset(error instanceof Error ? error.message : "unreachable"));
      })
      .finally(() => {
        if (!controller.signal.aborted) setRefreshing(false);
      });
    return () => controller.abort();
  }, [apiBase]);

  useHotkeys(
    useCallback(
      (event: KeyboardEvent) => {
        if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
          event.preventDefault();
          setPaletteOpen((open) => !open);
          return;
        }
        if (event.key === "Escape") {
          setPaletteOpen(false);
          return;
        }
        if (event.metaKey || event.ctrlKey || event.altKey) return;
        const match = VIEWS.find((view) => view.key === event.key);
        if (match) {
          event.preventDefault();
          go(match.view);
        }
      },
      [go],
    ),
  );

  const onApiBase = useCallback((base: string) => {
    rememberBase(base);
    setApiBase(base);
  }, []);

  const onGo = useCallback(
    (destination: Destination) => {
      if (destination.kind === "view") go(destination.view);
      else go("entities", destination.id);
    },
    [go],
  );

  const body = useMemo(() => {
    if (route.entity) {
      return (
        <EntityDetail
          data={data}
          entityId={route.entity}
          onBack={() => go("entities")}
        />
      );
    }
    switch (route.view) {
      case "entities":
        return <Entities data={data} onOpen={(id) => go("entities", id)} />;
      case "evidence":
        return <Evidence data={data} />;
      case "queues":
        return <Queues data={data} />;
      case "erasure":
        return <Erasure data={data} />;
      default:
        return <Overview data={data} onCase={() => go("evidence")} />;
    }
  }, [data, route, go]);

  return (
    <>
      <Shell
        data={data}
        views={VIEWS}
        current={route.view}
        onNavigate={(view) => go(view)}
        onPalette={() => setPaletteOpen(true)}
        theme={theme}
        onTheme={toggleTheme}
        apiBase={apiBase}
        onApiBase={onApiBase}
        refreshing={refreshing}
      >
        {body}
      </Shell>
      <CommandPalette
        open={paletteOpen}
        entities={data.entities}
        views={VIEWS.map(({ view, label, hint }) => ({ view, label, hint }))}
        onClose={() => setPaletteOpen(false)}
        onGo={onGo}
      />
    </>
  );
}
