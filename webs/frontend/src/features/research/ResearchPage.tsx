import React from "react";
import { BookOpen, Info, Lock, ShieldAlert } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { useResearchBenchmarksQuery, useResearchOverviewQuery } from "@/hooks/use-api";

export const ResearchPage: React.FC = () => {
  const { data: overview, isLoading: ovLoading } = useResearchOverviewQuery();
  const { data: benchmarks, isLoading: bmLoading } = useResearchBenchmarksQuery();

  if (ovLoading || bmLoading) {
    return (
      <div className="surface-panel p-8 text-center text-[14px] text-[var(--text-secondary)]">
        Loading verified ProofLens research metadata…
      </div>
    );
  }

  const m2ChartData =
    benchmarks?.m2_intervention_dev.map((row) => ({
      condition: row.condition.replace("Resolution ", "Res "),
      macroF1: Number((row.macro_f1_mean * 100).toFixed(2)),
    })) ?? [];

  return (
    <div className="space-y-7">
      {/* Page Hero */}
      <div>
        <h1 className="font-serif-editorial text-[42px] leading-[1.08] tracking-[-0.02em] text-[var(--text-primary)] sm:text-[48px]">
          Research &amp; verified evidence.
        </h1>
        <p className="mt-2 max-w-[760px] text-[15px] leading-relaxed text-[var(--text-secondary)]">
          Verified Seed 42 exploratory evidence and B00 development-split provenance for ProofLens
          on{" "}
          <code className="font-mono-tech text-[var(--text-primary)]">
            {overview?.dataset.release_id ?? "genimage-120k-v1"}
          </code>
          . Global multi-seed confirmatory test evaluation remains strictly locked.
        </p>
      </div>

      {/* Dataset Composition & Locked Test Notice */}
      {overview ? (
        <section className="surface-panel p-6">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <BookOpen className="h-4 w-4 text-[var(--text-secondary)]" />
              <h2 className="font-serif-editorial text-[26px] text-[var(--text-primary)]">
                Frozen dataset protocol
              </h2>
            </div>
            <span className="surface-chip px-3 py-1 font-mono-tech text-[12px] text-[var(--text-secondary)]">
              Plan {overview.dataset.sampling_plan_id} · {overview.dataset.total_images.toLocaleString()} images
            </span>
          </div>

          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            {Object.entries(overview.dataset.splits).map(([splitName, info]) => {
              const isLocked = info.status === "LOCKED";
              return (
                <div key={splitName} className="surface-card p-4">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono-tech text-[12px] uppercase text-[var(--text-secondary)]">
                      {splitName}
                    </span>
                    {isLocked ? (
                      <span className="inline-flex items-center gap-1 rounded border border-[var(--border)] px-1.5 py-0.5 font-mono-tech text-[10px] text-[var(--text-muted)]">
                        <Lock className="h-2.5 w-2.5" />
                        LOCKED
                      </span>
                    ) : (
                      <span className="font-mono-tech text-[10px] text-[var(--text-muted)]">
                        ACTIVE
                      </span>
                    )}
                  </div>
                  <div className="font-mono-tech mt-2 text-[24px] text-[var(--text-primary)]">
                    {info.total.toLocaleString()}
                  </div>
                  <div className="mt-1 font-mono-tech text-[11.5px] text-[var(--text-muted)]">
                    {info.real.toLocaleString()} REAL / {info.fake.toLocaleString()} FAKE
                  </div>
                </div>
              );
            })}
          </div>

          <div className="mt-4 grid grid-cols-1 gap-3 text-[12.5px] sm:grid-cols-2">
            <div className="surface-chip p-3">
              <span className="text-[var(--text-muted)]">Seen generator groups (6): </span>
              <span className="font-mono-tech text-[var(--text-primary)]">
                {overview.dataset.seen_generators.join(", ")}
              </span>
            </div>
            <div className="surface-chip p-3">
              <span className="text-[var(--text-muted)]">Unseen holdout groups (2): </span>
              <span className="font-mono-tech text-[var(--text-primary)]">
                {overview.dataset.unseen_generators.join(", ")}
              </span>
            </div>
          </div>
        </section>
      ) : null}

      {/* Verified SCRATCH_B00 Trained-from-Scratch Benchmarks (Active Default ResNet50) */}
      {benchmarks?.scratch_b00_benchmark ? (
        <section className="surface-panel p-6" data-testid="scratch-b00-benchmarks-section">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="font-serif-editorial text-[26px] text-[var(--text-primary)]">
                ResNet50 SCRATCH_B00 benchmarks (Trained from Scratch)
              </h2>
              <p className="mt-0.5 text-[13px] text-[var(--text-muted)]">
                {benchmarks.scratch_b00_benchmark.initialization} · Seed{" "}
                {benchmarks.scratch_b00_benchmark.seed} · Best Epoch{" "}
                {benchmarks.scratch_b00_benchmark.selected_epoch} /{" "}
                {benchmarks.scratch_b00_benchmark.completed_epochs} ·{" "}
                {benchmarks.scratch_b00_benchmark.parameters.toLocaleString()} params · Threshold{" "}
                {benchmarks.scratch_b00_benchmark.decision_threshold.toFixed(2)} (raw uncalibrated)
              </p>
            </div>
            <span className="surface-chip px-3 py-1 font-mono-tech text-[11.5px] text-[var(--text-primary)]">
              Active default · SHA-256{" "}
              {benchmarks.scratch_b00_benchmark.checkpoint_sha256.slice(0, 12)}
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-[12.5px]">
              <thead>
                <tr className="border-b border-[var(--border)] text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
                  <th className="py-2 pr-3 font-medium">Split</th>
                  <th className="py-2 pr-3 font-medium">Samples</th>
                  <th className="py-2 pr-3 font-medium">Accuracy</th>
                  <th className="py-2 pr-3 font-medium">Macro F1</th>
                  <th className="py-2 pr-3 font-medium">AUROC</th>
                  <th className="py-2 pr-3 font-medium">FAKE Recall</th>
                  <th className="py-2 font-medium">ECE</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)] font-mono-tech">
                {benchmarks.scratch_b00_benchmark.splits.map((row) => (
                  <tr key={row.split_key} className="text-[var(--text-body)]">
                    <td className="py-2.5 pr-3 text-[var(--text-primary)]">{row.split_label}</td>
                    <td className="py-2.5 pr-3">{row.num_samples.toLocaleString()}</td>
                    <td className="py-2.5 pr-3">{(row.accuracy * 100).toFixed(4)}%</td>
                    <td className="py-2.5 pr-3 text-[var(--text-primary)]">
                      {(row.macro_f1 * 100).toFixed(4)}%
                    </td>
                    <td className="py-2.5 pr-3">{row.auroc.toFixed(6)}</td>
                    <td className="py-2.5 pr-3">{(row.recall_fake * 100).toFixed(4)}%</td>
                    <td className="py-2.5">{(row.ece * 100).toFixed(4)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="mt-4 rounded-[10px] border border-[var(--border-subtle)] bg-[var(--surface-inset)] p-3.5 text-[12px] leading-relaxed text-[var(--text-secondary)]">
            <strong className="font-medium text-[var(--text-primary)]">
              Benchmark vs. single-image score:
            </strong>{" "}
            Values above are aggregate Seed 42 dataset benchmarks for{" "}
            <span className="font-mono-tech text-[var(--text-primary)]">SCRATCH_B00</span>{" "}
            (Dev→Unseen Macro F1 gap{" "}
            <span className="font-mono-tech text-[var(--text-primary)]">
              −{benchmarks.scratch_b00_benchmark.generalization_gaps_pp.dev_to_unseen_pp.toFixed(2)}{" "}
              pp
            </span>
            , Unseen FAKE recall{" "}
            <span className="font-mono-tech text-[var(--text-primary)]">48.61%</span>). Individual
            uploaded image predictions are raw sigmoid model scores, not guarantees of image
            authenticity.
          </div>
        </section>
      ) : null}

      {/* Verified Seed 42 Six-Model Exploratory Comparison (Historical Pretrained Track) */}
      {benchmarks?.seed42_six_model_comparison &&
      benchmarks.seed42_six_model_comparison.length > 0 ? (
        <section className="surface-panel p-6" data-testid="six-model-benchmarks-section">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="font-serif-editorial text-[26px] text-[var(--text-primary)]">
                Historical pretrained ResNet50 benchmarks (Seed 42)
              </h2>
              <p className="mt-0.5 text-[13px] text-[var(--text-muted)]">
                Macro F1 (not accuracy) at threshold 0.50 · Single-seed Seed 42 exploratory
                evidence · External OpenSDI n = 60 (exploratory) · No universal production winner
                declared.
              </p>
            </div>
            <span className="surface-chip px-3 py-1 font-mono-tech text-[11.5px] text-[var(--text-body)]">
              Integrated report · 37bb121f2b7f
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-[12.5px]">
              <thead>
                <tr className="border-b border-[var(--border)] text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
                  <th className="py-2 pr-3 font-medium">Model</th>
                  <th className="py-2 pr-3 font-medium">Dev F1</th>
                  <th className="py-2 pr-3 font-medium">Seen F1</th>
                  <th className="py-2 pr-3 font-medium">Unseen F1</th>
                  <th className="py-2 pr-3 font-medium">Mean Corr. Unseen</th>
                  <th className="py-2 pr-3 font-medium">External F1 (n=60)</th>
                  <th className="py-2 pr-3 font-medium">Raw Unseen Sat.</th>
                  <th className="py-2 font-medium">Frozen T</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)] font-mono-tech">
                {benchmarks.seed42_six_model_comparison.map((row) => (
                  <tr key={row.arm} className="text-[var(--text-body)]">
                    <td className="py-2.5 pr-3 text-[var(--text-primary)]">
                      {row.arm}
                      {row.arm === "B11-LS-FT" ? (
                        <span className="ml-1.5 rounded border border-[var(--border)] px-1 py-0.5 text-[9.5px] uppercase text-[var(--text-muted)]">
                          Pretrained LS
                        </span>
                      ) : null}
                    </td>
                    <td className="py-2.5 pr-3">{row.dev_clean_macro_f1_pct.toFixed(2)}%</td>
                    <td className="py-2.5 pr-3">{row.seen_clean_macro_f1_pct.toFixed(2)}%</td>
                    <td className="py-2.5 pr-3">{row.unseen_clean_macro_f1_pct.toFixed(2)}%</td>
                    <td className="py-2.5 pr-3">
                      {row.mean_corrupted_unseen_macro_f1_pct.toFixed(2)}%
                    </td>
                    <td className="py-2.5 pr-3">{row.external_clean_macro_f1_pct.toFixed(2)}%</td>
                    <td className="py-2.5 pr-3">{row.raw_unseen_saturation_pct.toFixed(2)}%</td>
                    <td className="py-2.5">{row.frozen_temperature.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="mt-4 rounded-[10px] border border-[var(--border-subtle)] bg-[var(--surface-inset)] p-3.5 text-[12px] leading-relaxed text-[var(--text-secondary)]">
            <strong className="font-medium text-[var(--text-primary)]">
              Why Raw mode is default for B11-LS-FT:
            </strong>{" "}
            Label Smoothing fine-tuning reduces raw saturation to{" "}
            <span className="font-mono-tech text-[var(--text-primary)]">0.11%</span> (Unseen) and{" "}
            <span className="font-mono-tech text-[var(--text-primary)]">0.00%</span> (External,
            n=60), but applying its Dev-fitted frozen temperature (T=0.5936) sharpens logits and
            restores saturation under shift to{" "}
            <span className="font-mono-tech text-[var(--text-primary)]">59.63%</span> (Unseen)
            and <span className="font-mono-tech text-[var(--text-primary)]">43.33%</span>{" "}
            (External).
          </div>
        </section>
      ) : null}

      {/* Verified M1.3 ResNet50 B00 Development-Split Benchmarks */}
      {benchmarks ? (
        <section className="surface-panel p-6" data-testid="research-benchmarks-section">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="font-serif-editorial text-[26px] text-[var(--text-primary)]">
                ResNet50 B00 multi-seed benchmarks (Dev only)
              </h2>
              <p className="mt-0.5 text-[13px] text-[var(--text-muted)]">
                {benchmarks.evidence_scope}
              </p>
            </div>
            <span className="surface-chip px-3 py-1 font-mono-tech text-[12px] text-[var(--text-body)]">
              3-seed mean Macro F1: {(benchmarks.resnet50_b00_dev_summary.macro_f1_mean * 100).toFixed(2)}%
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full border-collapse text-left text-[13px]">
              <thead>
                <tr className="border-b border-[var(--border)] text-[11.5px] uppercase tracking-wider text-[var(--text-muted)]">
                  <th className="py-2 pr-4 font-medium">Seed</th>
                  <th className="py-2 pr-4 font-medium">Selected Epoch</th>
                  <th className="py-2 pr-4 font-medium">Dev Accuracy</th>
                  <th className="py-2 pr-4 font-medium">Dev Macro F1</th>
                  <th className="py-2 pr-4 font-medium">Dev AUROC</th>
                  <th className="py-2 pr-4 font-medium">Errors (FP / FN)</th>
                  <th className="py-2 font-medium">Split Scope</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border-subtle)] font-mono-tech">
                {benchmarks.resnet50_b00_multiseed_dev.map((row) => (
                  <tr key={row.seed} className="text-[var(--text-body)]">
                    <td className="py-2.5 pr-4 text-[var(--text-primary)]">{row.seed}</td>
                    <td className="py-2.5 pr-4">
                      {row.selected_epoch} / {row.completed_epochs}
                    </td>
                    <td className="py-2.5 pr-4">{(row.accuracy * 100).toFixed(2)}%</td>
                    <td className="py-2.5 pr-4 text-[var(--text-primary)]">
                      {row.macro_f1.toFixed(4)}
                    </td>
                    <td className="py-2.5 pr-4">{row.auroc.toFixed(6)}</td>
                    <td className="py-2.5 pr-4">
                      {row.total_errors} ({row.fp} / {row.fn})
                    </td>
                    <td className="py-2.5 text-[11.5px] text-[var(--text-muted)]">DEV ONLY</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Explicit Test-Set & Other-Architecture Unavailable Disclosures */}
          <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2">
            <div className="surface-chip flex items-start gap-2.5 p-3.5 text-[12.5px] text-[var(--text-secondary)]">
              <Lock className="mt-0.5 h-4 w-4 shrink-0 text-[var(--text-muted)]" />
              <div>
                <div className="font-medium text-[var(--text-primary)]">
                  Independent test splits
                </div>
                <div className="mt-1 font-mono-tech text-[11.5px] text-[var(--text-muted)]">
                  Seen Test: {benchmarks.test_sets_status.seen_test}
                  <br />
                  Unseen Test: {benchmarks.test_sets_status.unseen_test}
                </div>
              </div>
            </div>

            <div className="surface-chip flex items-start gap-2.5 p-3.5 text-[12.5px] text-[var(--text-secondary)]">
              <Info className="mt-0.5 h-4 w-4 shrink-0 text-[var(--text-muted)]" />
              <div>
                <div className="font-medium text-[var(--text-primary)]">
                  Other CNN architectures
                </div>
                <div className="mt-1 text-[12px] text-[var(--text-muted)]">
                  MobileNetV3-Large, DenseNet121, and ConvNeXt-Tiny benchmarks are unavailable until
                  those research tracks complete training.
                </div>
              </div>
            </div>
          </div>
        </section>
      ) : null}

      {/* Verified M2 Intervention Sensitivity */}
      {benchmarks ? (
        <section className="surface-panel p-6">
          <h2 className="font-serif-editorial text-[26px] text-[var(--text-primary)]">
            M2 perturbation sensitivity (ResNet50 B00 · 3-seed Dev mean)
          </h2>
          <p className="mt-1 text-[13px] text-[var(--text-secondary)]">
            Demonstrates severe degradation under JPEG compression and native downsampling — proving
            why original file bytes must never be silently altered prior to inference.
          </p>

          <div className="mt-5 grid grid-cols-1 gap-6 lg:grid-cols-[1.15fr_1fr]">
            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-[12.5px]">
                <thead>
                  <tr className="border-b border-[var(--border)] text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
                    <th className="py-2 pr-3 font-medium">Condition</th>
                    <th className="py-2 pr-3 font-medium">Macro F1</th>
                    <th className="py-2 pr-3 font-medium">Δ (pp)</th>
                    <th className="py-2 pr-3 font-medium">95% Bootstrap CI</th>
                    <th className="py-2 font-medium">AUROC</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border-subtle)] font-mono-tech">
                  {benchmarks.m2_intervention_dev.map((row) => (
                    <tr key={row.condition_id} className="text-[var(--text-body)]">
                      <td className="py-2 pr-3 font-sans text-[13px] text-[var(--text-primary)]">
                        {row.condition}
                      </td>
                      <td className="py-2 pr-3">{(row.macro_f1_mean * 100).toFixed(2)}%</td>
                      <td className="py-2 pr-3">
                        {row.delta_macro_f1_pp === 0
                          ? "0.00"
                          : row.delta_macro_f1_pp.toFixed(2)}
                      </td>
                      <td className="py-2 pr-3 text-[11.5px] text-[var(--text-muted)]">
                        [{row.ci_95_low_pp.toFixed(2)}, {row.ci_95_high_pp.toFixed(2)}]
                      </td>
                      <td className="py-2">{row.auroc_mean.toFixed(4)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="h-[250px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={m2ChartData} margin={{ top: 8, right: 8, left: -16, bottom: 20 }}>
                  <CartesianGrid stroke="var(--border-subtle)" strokeDasharray="3 3" vertical={false} />
                  <XAxis
                    dataKey="condition"
                    angle={-22}
                    textAnchor="end"
                    height={54}
                    tick={{ fill: "var(--text-secondary)", fontSize: 11 }}
                    axisLine={{ stroke: "var(--border)" }}
                    tickLine={false}
                  />
                  <YAxis
                    domain={[40, 100]}
                    tick={{ fill: "var(--text-muted)", fontSize: 11 }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "var(--surface)",
                      borderColor: "var(--border)",
                      borderRadius: "8px",
                      color: "var(--text-primary)",
                      fontSize: "12px",
                    }}
                  />
                  <Bar dataKey="macroF1" fill="var(--text-primary)" radius={[4, 4, 0, 0]} maxBarSize={34} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </section>
      ) : null}

      {/* Experiment Matrix, Limitations, and Provenance */}
      {overview ? (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <section className="surface-panel p-6">
            <h2 className="font-serif-editorial text-[24px] text-[var(--text-primary)]">
              ResNet50 factorial experiment matrix
            </h2>
            <div className="mt-4 space-y-2.5">
              {overview.experiments.map((exp) => (
                <div
                  key={exp.experiment_id}
                  className="surface-card flex items-center justify-between gap-3 px-4 py-3 text-[13px]"
                >
                  <div>
                    <div className="font-medium text-[var(--text-primary)]">
                      <span className="font-mono-tech mr-2">{exp.experiment_id}</span>
                      {exp.name}
                    </div>
                    <div className="mt-0.5 font-mono-tech text-[11.5px] text-[var(--text-muted)]">
                      JPEG aug: {exp.jpeg_augmentation ? "ON" : "OFF"} · Res aug:{" "}
                      {exp.resolution_augmentation ? "ON" : "OFF"}
                    </div>
                  </div>
                  <span className="surface-chip shrink-0 px-2.5 py-1 font-mono-tech text-[11px] text-[var(--text-secondary)]">
                    {exp.status === "ACTIVE_DEFAULT_SEED42_SCRATCH"
                      ? "Default · From Scratch"
                      : exp.status === "COMPLETED_SEED42_EXPLORATORY"
                        ? "Seed 42 Evaluated"
                        : exp.status === "COMPLETED_DEV_EVALUATED"
                          ? "Dev Evaluated"
                          : "Planned"}
                  </span>
                </div>
              ))}
            </div>
          </section>

          <section className="surface-panel p-6">
            <div className="flex items-center gap-2">
              <ShieldAlert className="h-4 w-4 text-[var(--text-secondary)]" />
              <h2 className="font-serif-editorial text-[24px] text-[var(--text-primary)]">
                Documented research limitations
              </h2>
            </div>
            <ul className="mt-4 space-y-2.5 pl-4 text-[13px] leading-relaxed text-[var(--text-secondary)] list-disc">
              {overview.limitations.map((lim, i) => (
                <li key={i}>{lim}</li>
              ))}
            </ul>
          </section>
        </div>
      ) : null}
    </div>
  );
};
