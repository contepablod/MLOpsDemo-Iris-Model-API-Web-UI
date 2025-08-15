import React from "react";
import { createRoot } from "react-dom/client";
import App from "./app";
import "./styles.css";

createRoot(document.getElementById("root")!).render(<App />);
document.documentElement.setAttribute("data-theme", "light"); // or "dark"
