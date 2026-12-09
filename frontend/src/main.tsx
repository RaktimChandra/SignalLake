import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import "./styles/base.css";
import "./styles/layout.css";
import "./styles/components.css";

const host = document.getElementById("root");
if (!host) throw new Error("#root is missing from the document");

createRoot(host).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
