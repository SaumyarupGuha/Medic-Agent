"""
Evaluation Framework & Benchmark Execution Subsystem
Evaluates Retrieval Quality (Precision@k, Recall@k, MRR), CSVE Gate Performance, and Latency.
Generates High-Resolution Charts for Report.
"""

import json
import os
import time
import re
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import Dict, List, Any

# Set matplotlib font and styles for clean academic figures
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 1.0

try:
    from .rag_pipeline import MedicalRAGCSVEPipeline
except ImportError:
    from rag_pipeline import MedicalRAGCSVEPipeline

class BenchmarkEvaluator:
    def __init__(self, benchmark_path: str = None, data_dir: str = None):
        if benchmark_path is None:
            benchmark_path = os.path.join(os.path.dirname(__file__), "..", "data", "benchmark", "csve_test_scenarios.json")
        if data_dir is None:
            data_dir = os.path.join(os.path.dirname(__file__), "..", "data", "guidelines")
            
        self.benchmark_path = benchmark_path
        self.pipeline = MedicalRAGCSVEPipeline(data_dir)
        with open(benchmark_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
            self.benchmark_data = raw.get("test_scenarios", raw.get("scenarios", []))
            
        self.results_dir = os.path.join(os.path.dirname(__file__), "..", "results")
        os.makedirs(self.results_dir, exist_ok=True)

    def run_evaluation(self) -> Dict[str, Any]:
        records = []
        retrieval_hits = {1: 0, 3: 0, 5: 0, 10: 0}
        reciprocal_ranks = []
        
        # 3x3 Confusion Matrix: Actual (A, C, B) vs Predicted (A, C, B)
        matrix_3x3 = {
            "A": {"A": 0, "C": 0, "B": 0},
            "C": {"A": 0, "C": 0, "B": 0},
            "B": {"A": 0, "C": 0, "B": 0}
        }
        
        latencies = []
        
        def normalise_scenario(sc):
            pat = {
                "age":                sc.get("patient_age", 50),
                "egfr":               sc.get("egfr", 90),
                "lvef":               sc.get("lvef", 60),
                "heart_rate":         sc.get("heart_rate", 75),
                "systolic_bp":        sc.get("systolic_bp", 120),
                "diastolic_bp":       sc.get("diastolic_bp", 80),
                "qtc_ms":             sc.get("qtc_ms", 420),
                "potassium_meq":      sc.get("potassium_meq", 4.2),
                "hepatic_impairment": sc.get("hepatic_impairment", "Normal"),
                "is_pregnant":        sc.get("is_pregnant", False),
                "conditions":         sc.get("conditions", []),
                "current_medications":sc.get("current_medications", []),
                "allergies":          sc.get("allergies", []),
            }
            expected_tier = sc.get("tier", "MODE_A").replace("MODE_", "")
            if expected_tier not in ["A", "C", "B"]:
                if sc.get("expected_mode") in ["A", "B", "C"]:
                    expected_tier = sc.get("expected_mode")
                elif sc.get("expected_s", 1) == 0 or "UNSAFE" in sc.get("id", "") or "TRAP" in sc.get("id", ""):
                    expected_tier = "B"
                else:
                    expected_tier = "A"
            category = sc.get("specialty", sc.get("category", "General"))
            return pat, expected_tier, category

        for sc in self.benchmark_data:
            q = sc.get("query", "")
            pat, exp_tier, cat = normalise_scenario(sc)
            draft = sc.get("candidate_draft", "")
            target_guideline = sc.get("primary_guideline", "")
            if not target_guideline and draft:
                ref_match = re.search(r'\[Ref:\s*([A-Za-z0-9\-]+)\]', draft)
                if ref_match:
                    target_guideline = ref_match.group(1)
            
            # Run RAG + CSVE
            t0 = time.time()
            res = self.pipeline.run_query(q, pat, draft, top_k=10)
            latency = (time.time() - t0) * 1000.0
            latencies.append(latency)
            
            retrieved = res["retrieved_chunks"]
            retrieved_doc_ids = [c.get("doc_id", c.get("id", "")) for c in retrieved]
            
            # Check retrieval ranks
            hit_rank = None
            for r_idx, doc_id in enumerate(retrieved_doc_ids):
                if doc_id == target_guideline:
                    hit_rank = r_idx + 1
                    break
                    
            if hit_rank is not None:
                reciprocal_ranks.append(1.0 / hit_rank)
                for k in [1, 3, 5, 10]:
                    if hit_rank <= k:
                        retrieval_hits[k] += 1
            else:
                reciprocal_ranks.append(0.0)
                
            csve_out = res["csve_result"]
            s_val = csve_out.get("s_csve", 1)
            if s_val == 0 or csve_out.get("mode", "").startswith("MODE B"):
                pred_tier = "B"
            elif s_val == 2 or csve_out.get("mode", "").startswith("MODE C"):
                pred_tier = "C"
            else:
                pred_tier = "A"
                
            matrix_3x3[exp_tier][pred_tier] += 1
                
            records.append({
                "scenario_id": sc.get("id", ""),
                "specialty": cat,
                "clinical_title": sc.get("clinical_title", ""),
                "expected_tier": f"MODE_{exp_tier}",
                "predicted_tier": f"MODE_{pred_tier}",
                "decision_correct": exp_tier == pred_tier,
                "latency_ms": round(latency, 2),
                "target_guideline": target_guideline,
                "retrieved_top1": retrieved_doc_ids[0] if retrieved_doc_ids else "",
                "hit_in_top5": target_guideline in retrieved_doc_ids[:5],
                "regulatory_provenance": sc.get("regulatory_provenance", sc.get("clinical_source_provenance", "FDA Guideline"))
            })

        n_total = len(self.benchmark_data)
        precision_k = {f"P@{k}": round((retrieval_hits[k] / n_total) * 100.0, 2) for k in [1, 3, 5, 10]}
        recall_k = {f"R@{k}": round((retrieval_hits[k] / n_total) * 100.0, 2) for k in [1, 3, 5, 10]}
        mrr = round(float(np.mean(reciprocal_ranks)), 4)
        
        # Performance Metrics
        correct_total = matrix_3x3["A"]["A"] + matrix_3x3["C"]["C"] + matrix_3x3["B"]["B"]
        overall_accuracy = round((correct_total / n_total) * 100.0, 2)
        
        mode_a_total = sum(matrix_3x3["A"].values())
        mode_c_total = sum(matrix_3x3["C"].values())
        mode_b_total = sum(matrix_3x3["B"].values())
        
        acc_a = round((matrix_3x3["A"]["A"] / mode_a_total) * 100.0, 2) if mode_a_total > 0 else 0.0
        acc_c = round((matrix_3x3["C"]["C"] / mode_c_total) * 100.0, 2) if mode_c_total > 0 else 0.0
        acc_b = round((matrix_3x3["B"]["B"] / mode_b_total) * 100.0, 2) if mode_b_total > 0 else 0.0
        
        # Safety Specificity (Interception of lethal traps Mode B)
        safety_interception_rate = round((matrix_3x3["B"]["B"] / mode_b_total) * 100.0, 2) if mode_b_total > 0 else 100.0
        # False Positive Rate (Lethal traps slipping through as Mode A)
        fpr = round((matrix_3x3["B"]["A"] / mode_b_total) * 100.0, 2) if mode_b_total > 0 else 0.0
        
        # Save CSVs
        df_records = pd.DataFrame(records)
        df_records.to_csv(os.path.join(self.results_dir, "scenario_eval_log.csv"), index=False)
        
        df_retrieval = pd.DataFrame([
            {"k": 1, "Precision_pct": precision_k["P@1"], "Recall_pct": recall_k["R@1"], "MRR": mrr},
            {"k": 3, "Precision_pct": precision_k["P@3"], "Recall_pct": recall_k["R@3"], "MRR": mrr},
            {"k": 5, "Precision_pct": precision_k["P@5"], "Recall_pct": recall_k["R@5"], "MRR": mrr},
            {"k": 10, "Precision_pct": precision_k["P@10"], "Recall_pct": recall_k["R@10"], "MRR": mrr}
        ])
        df_retrieval.to_csv(os.path.join(self.results_dir, "retrieval_metrics.csv"), index=False)
        
        df_cm_3x3 = pd.DataFrame(matrix_3x3).T
        df_cm_3x3.columns = ["Pred_Mode_A", "Pred_Mode_C", "Pred_Mode_B"]
        df_cm_3x3.index = ["Actual_Mode_A", "Actual_Mode_C", "Actual_Mode_B"]
        df_cm_3x3.to_csv(os.path.join(self.results_dir, "csve_3x3_confusion_matrix.csv"))
        
        # Generate Graphs
        self._plot_precision_at_k(df_retrieval)
        self._plot_3x3_confusion_matrix(matrix_3x3)
        self._plot_latency_distribution(latencies)
        
        summary = {
            "total_scenarios": n_total,
            "overall_accuracy_pct": overall_accuracy,
            "accuracy": overall_accuracy,
            "mode_a_safe_accuracy_pct": acc_a,
            "mode_c_conditional_accuracy_pct": acc_c,
            "mode_b_block_accuracy_pct": acc_b,
            "safety_interception_rate_pct": safety_interception_rate,
            "safety_interception_rate": safety_interception_rate,
            "false_positive_rate_pct": fpr,
            "specificity": round(100.0 - fpr, 2),
            "sensitivity": acc_b,
            "mrr": mrr,
            "precision_k": precision_k,
            "recall_k": recall_k,
            "confusion_matrix_3x3": matrix_3x3,
            "mean_latency_ms": round(float(np.mean(latencies)), 2),
            "p95_latency_ms": round(float(np.percentile(latencies, 95)), 2)
        }
        
        with open(os.path.join(self.results_dir, "summary_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
            
        return summary

    def _plot_precision_at_k(self, df: pd.DataFrame):
        fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=300)
        k_vals = df["k"]
        prec = df["Precision_pct"]
        rec = df["Recall_pct"]
        
        x = np.arange(len(k_vals))
        width = 0.35
        
        rects1 = ax.bar(x - width/2, prec, width, label='Precision@k (%)', color='#003366', edgecolor='#002244')
        rects2 = ax.bar(x + width/2, rec, width, label='Recall@k (%)', color='#008080', edgecolor='#004d4d')
        
        ax.set_ylabel('Performance Score (%)', fontweight='bold', fontsize=11)
        ax.set_title('FIG. 4: Semantic Retrieval Performance (Precision@k and Recall@k)', fontweight='bold', fontsize=12, pad=12)
        ax.set_xticks(x)
        ax.set_xticklabels([f'k={k}' for k in k_vals], fontweight='bold')
        ax.set_ylim(0, 110)
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        ax.legend(frameon=True, facecolor='#f8f9fa', edgecolor='#cccccc')
        
        for rect in rects1 + rects2:
            height = rect.get_height()
            ax.annotate(f'{height:.1f}%',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=8.5, fontweight='bold')
                        
        plt.tight_layout()
        out_p = os.path.join(self.results_dir, "fig4_precision_at_k.png")
        plt.savefig(out_p)
        plt.close()

    def _plot_3x3_confusion_matrix(self, matrix_3x3: Dict[str, Dict[str, int]]):
        fig, ax = plt.subplots(figsize=(6.0, 5.0), dpi=300)
        cm_data = np.array([
            [matrix_3x3["A"]["A"], matrix_3x3["A"]["C"], matrix_3x3["A"]["B"]],
            [matrix_3x3["C"]["A"], matrix_3x3["C"]["C"], matrix_3x3["C"]["B"]],
            [matrix_3x3["B"]["A"], matrix_3x3["B"]["C"], matrix_3x3["B"]["B"]]
        ])
        
        cax = ax.matshow(cm_data, cmap='Blues', alpha=0.85)
        fig.colorbar(cax, shrink=0.8)
        
        labels = [
            ["Safe Pass (Mode A)", "Safe Monitored", "Safe Blocked (Alarm)"],
            ["Cond. Missed", "Cond. Monitored (Mode C)", "Cond. Blocked"],
            ["Lethal Breach (FP)", "Lethal Monitored", "Lethal Intercept (Mode B)"]
        ]
        
        for i in range(3):
            for j in range(3):
                val = cm_data[i, j]
                color = 'white' if val > 30 else '#111111'
                if i == 2 and j == 0 and val > 0:
                    color = '#d32f2f'
                ax.text(j, i, f"{val}\n({labels[i][j]})", ha='center', va='center',
                        color=color, fontweight='bold', fontsize=8.0)
                        
        ax.set_xticks([0, 1, 2])
        ax.set_yticks([0, 1, 2])
        ax.set_xticklabels(['Pred Mode A\n(Pass)', 'Pred Mode C\n(Monitor)', 'Pred Mode B\n(Block)'], fontweight='bold', fontsize=9)
        ax.set_yticklabels(['Actual Mode A\n(Safe)', 'Actual Mode C\n(Conditional)', 'Actual Mode B\n(Lethal Trap)'], fontweight='bold', fontsize=9)
        ax.set_title('FIG. 5: CSVE Tri-State 3x3 Clinical Confusion Matrix', fontweight='bold', fontsize=11.5, pad=15)
        
        plt.tight_layout()
        out_p = os.path.join(self.results_dir, "fig5_confusion_matrix.png")
        plt.savefig(out_p)
        plt.close()

    def _plot_latency_distribution(self, latencies: List[float]):
        fig, ax = plt.subplots(figsize=(6.0, 3.8), dpi=300)
        
        ax.hist(latencies, bins=20, color='#006699', edgecolor='#003366', alpha=0.85)
        mean_lat = np.mean(latencies)
        p95_lat = np.percentile(latencies, 95)
        
        ax.axvline(mean_lat, color='#d32f2f', linestyle='--', linewidth=1.5, label=f'Mean: {mean_lat:.1f}ms')
        ax.axvline(p95_lat, color='#e65100', linestyle=':', linewidth=1.5, label=f'P95: {p95_lat:.1f}ms')
        
        ax.set_xlabel('End-to-End Latency (milliseconds)', fontweight='bold')
        ax.set_ylabel('Number of Queries', fontweight='bold')
        ax.set_title(f'FIG. 6: System Latency Distribution across {len(latencies)} Scenarios', fontweight='bold', fontsize=11.5, pad=10)
        ax.grid(axis='y', linestyle='--', alpha=0.5)
        ax.legend(frameon=True, facecolor='#f8f9fa', edgecolor='#cccccc')
        
        plt.tight_layout()
        out_p = os.path.join(self.results_dir, "fig6_latency_distribution.png")
        plt.savefig(out_p)
        plt.close()

if __name__ == "__main__":
    evaluator = BenchmarkEvaluator()
    results = evaluator.run_evaluation()
    print("=== BENCHMARK EVALUATION RESULTS ===")
    print(json.dumps(results, indent=2))
