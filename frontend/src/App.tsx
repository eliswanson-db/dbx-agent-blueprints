import { Navigate, Route, Routes } from "react-router-dom";
import { Layout } from "@/components/Layout";
import { Approaches } from "@/pages/Approaches";
import { Benchmark } from "@/pages/Benchmark";
import { EvalDataset } from "@/pages/EvalDataset";
import { Playground } from "@/pages/Playground";
import { Traces } from "@/pages/Traces";

export default function App() {
  return (
    <Layout>
      <Routes>
        <Route path="/" element={<Navigate to="/benchmark" replace />} />
        <Route path="/benchmark" element={<Benchmark />} />
        <Route path="/playground" element={<Playground />} />
        <Route path="/approaches" element={<Approaches />} />
        <Route path="/eval-dataset" element={<EvalDataset />} />
        <Route path="/traces" element={<Traces />} />
      </Routes>
    </Layout>
  );
}
