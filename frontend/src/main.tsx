import React from "react";
import ReactDOM from "react-dom/client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { RouterProvider, createBrowserRouter, Navigate } from "react-router-dom";

import App from "./App";
import LineMonitor from "./pages/LineMonitor";
import ReviewQueue from "./pages/ReviewQueue";
import PolicyStudio from "./pages/PolicyStudio";
import ModelEval from "./pages/ModelEval";
import AuditDrift from "./pages/AuditDrift";
import "./styles.css";

const queryClient = new QueryClient({
  defaultOptions: {
    queries: { retry: 1, refetchOnWindowFocus: false, staleTime: 5_000 },
  },
});

const router = createBrowserRouter([
  {
    path: "/",
    element: <App />,
    children: [
      { index: true, element: <Navigate to="/monitor" replace /> },
      { path: "monitor", element: <LineMonitor /> },
      { path: "queue", element: <ReviewQueue /> },
      { path: "policy", element: <PolicyStudio /> },
      { path: "model", element: <ModelEval /> },
      { path: "audit", element: <AuditDrift /> },
    ],
  },
]);

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <QueryClientProvider client={queryClient}>
      <RouterProvider router={router} />
    </QueryClientProvider>
  </React.StrictMode>,
);
