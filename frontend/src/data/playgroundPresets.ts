/** Curated comparisons for customer / internal demos (IDs match API approach keys). */
export type PlaygroundPreset = {
  id: string;
  label: string;
  leftId: string;
  rightId: string;
  sampleQuestion: string;
};

export const PLAYGROUND_PRESETS: PlaygroundPreset[] = [
  {
    id: "rag_vs_langgraph",
    label: "Vector RAG vs LangGraph",
    leftId: "R02_simple_rag",
    rightId: "A02_langgraph_agent",
    sampleQuestion:
      "How many Phase III NSCLC trials are currently recruiting, and what does the latest protocol amendment say about dose modifications for peripheral neuropathy?",
  },
  {
    id: "genie_vs_router",
    label: "Genie NL-to-SQL vs Simple Router",
    leftId: "R03_genie_tool",
    rightId: "A04_simple_router",
    sampleQuestion:
      "What is the average enrollment across all active trials in the dataset, broken down by phase?",
  },
  {
    id: "prompt_stuffing_vs_rag",
    label: "Prompt Stuffing vs Simple RAG",
    leftId: "R01_prompt_stuffing",
    rightId: "R02_simple_rag",
    sampleQuestion:
      "Summarize the key eligibility changes in the most recent protocol amendment for trial ONCO-301.",
  },
  {
    id: "rag_vs_genie_rag_fusion",
    label: "Simple RAG vs Genie+RAG fusion",
    leftId: "R02_simple_rag",
    rightId: "R04_genie_plus_rag",
    sampleQuestion:
      "How many Phase III NSCLC trials are recruiting, and what dose-modification rules appear in the latest protocol text for peripheral neuropathy?",
  },
  {
    id: "genie_fusion_vs_enriched_genie",
    label: "Genie+RAG fusion vs Enriched Genie",
    leftId: "R04_genie_plus_rag",
    rightId: "R09_enriched_genie",
    sampleQuestion:
      "Compare enrollment targets and key exclusion criteria across Phase III trials for the same indication in the dataset.",
  },
];
