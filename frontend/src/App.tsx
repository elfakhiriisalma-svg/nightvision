import { Route, Routes } from "react-router-dom";

import { Layout } from "./components/Layout";
import { BenchmarksPage } from "./pages/BenchmarksPage";
import { EnhancePage } from "./pages/EnhancePage";
import { HistoryPage } from "./pages/HistoryPage";
import { JobPage } from "./pages/JobPage";
import { NotFoundPage } from "./pages/NotFoundPage";

export function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<EnhancePage />} />
        <Route path="benchmarks" element={<BenchmarksPage />} />
        <Route path="history" element={<HistoryPage />} />
        <Route path="jobs/:jobId" element={<JobPage />} />
        <Route path="*" element={<NotFoundPage />} />
      </Route>
    </Routes>
  );
}
