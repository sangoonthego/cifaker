import React, { useRef, useState } from "react";
import {
  Crop,
  Database,
  Image as ImageIcon,
  LayoutGrid,
  Maximize2,
  RefreshCw,
  Upload,
  X,
  ChevronRight,
  AlertCircle,
} from "lucide-react";
import { useAnalysisStore } from "@/stores/analysis-store";
import {
  ACCEPTED_IMAGE_EXTENSIONS,
  MAX_CLIENT_FILE_BYTES,
  SAMPLE_IMAGES,
  formatBytes,
  inferFormatFromFile,
  readImageDimensions,
} from "@/utils/format";
import type { SampleImageItem } from "@/types/api";

export const ImageWorkspaceCard: React.FC = () => {
  const selectedImage = useAnalysisStore((s) => s.selectedImage);
  const setSelectedImage = useAnalysisStore((s) => s.setSelectedImage);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [loadingSampleId, setLoadingSampleId] = useState<string | null>(null);
  const [fileError, setFileError] = useState<string | null>(null);
  const [previewCoverMode, setPreviewCoverMode] = useState(false);
  const [lightboxOpen, setLightboxOpen] = useState(false);

  async function selectLocalFile(file: File, sourceKind: "upload" | "sample", sampleId?: string) {
    setFileError(null);
    if (file.size === 0) {
      setFileError("The selected file is empty.");
      return;
    }
    if (file.size > MAX_CLIENT_FILE_BYTES) {
      setFileError(`File size (${formatBytes(file.size)}) exceeds the 20 MB limit.`);
      return;
    }

    try {
      const { width, height, previewUrl } = await readImageDimensions(file);
      setPreviewCoverMode(false);
      setSelectedImage({
        file,
        previewUrl,
        filename: file.name,
        sizeBytes: file.size,
        width,
        height,
        formatLabel: inferFormatFromFile(file),
        sourceKind,
        sampleId,
        selectionKey: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
      });
    } catch (err) {
      setFileError(
        err instanceof Error
          ? err.message
          : "Unable to read the selected image. Choose a valid JPEG, PNG, WEBP, BMP, or TIFF file.",
      );
    }
  }

  async function handleSampleSelect(sample: SampleImageItem) {
    setFileError(null);
    setLoadingSampleId(sample.id);
    try {
      const resp = await fetch(sample.url);
      if (!resp.ok) {
        throw new Error(`Could not load sample image "${sample.title}".`);
      }
      const blob = await resp.blob();
      // Preserve exact original sample JPEG bytes inside a File object
      const file = new File([blob], sample.filename, { type: blob.type || "image/jpeg" });
      await selectLocalFile(file, "sample", sample.id);
    } catch (err) {
      setFileError(err instanceof Error ? err.message : "Failed to load sample image.");
    } finally {
      setLoadingSampleId(null);
    }
  }

  function handleFileChange(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (file) {
      void selectLocalFile(file, "upload");
    }
  }

  function handleDrop(event: React.DragEvent<HTMLDivElement>) {
    event.preventDefault();
    setIsDragging(false);
    const file = event.dataTransfer.files?.[0];
    if (file) {
      void selectLocalFile(file, "upload");
    }
  }

  const nextSample = () => {
    if (!selectedImage?.sampleId) {
      void handleSampleSelect(SAMPLE_IMAGES[0]);
      return;
    }
    const idx = SAMPLE_IMAGES.findIndex((s) => s.id === selectedImage.sampleId);
    const next = SAMPLE_IMAGES[(idx + 1) % SAMPLE_IMAGES.length];
    void handleSampleSelect(next);
  };

  return (
    <section
      aria-label="Input image workspace"
      className="surface-panel p-5 sm:p-6"
      onDragOver={(e) => {
        e.preventDefault();
        setIsDragging(true);
      }}
      onDragLeave={() => setIsDragging(false)}
      onDrop={handleDrop}
    >
      <input
        ref={fileInputRef}
        type="file"
        accept={ACCEPTED_IMAGE_EXTENSIONS.join(",")}
        onChange={handleFileChange}
        className="sr-only"
        aria-label="Upload image file"
        data-testid="image-file-input"
      />

      {/* Panel Header */}
      <div className="mb-4 flex items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <ImageIcon className="h-[18px] w-[18px] text-[var(--text-secondary)]" />
          <h2 className="font-sans text-[16px] font-medium tracking-[-0.01em] text-[var(--text-primary)]">
            Input image
          </h2>
        </div>

        {selectedImage ? (
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="btn-secondary-charcoal inline-flex cursor-pointer items-center gap-1.5 px-3 py-1.5 text-[13px] font-medium"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Replace
          </button>
        ) : (
          <button
            type="button"
            onClick={() => fileInputRef.current?.click()}
            className="btn-secondary-charcoal inline-flex cursor-pointer items-center gap-1.5 px-3 py-1.5 text-[13px] font-medium"
          >
            <Upload className="h-3.5 w-3.5" />
            Browse files
          </button>
        )}
      </div>

      {/* Error Notice */}
      {fileError ? (
        <div
          role="alert"
          className="mb-3.5 flex items-start gap-2 rounded-[10px] border border-[var(--border-highlight)] bg-[var(--surface-inset)] px-3.5 py-2.5 text-[12.5px] text-[var(--text-primary)]"
        >
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-[var(--text-secondary)]" />
          <span>{fileError}</span>
        </div>
      ) : null}

      {/* Main Preview or Empty Upload Area */}
      {selectedImage ? (
        <div className="animate-fade-in">
          <div
            className={[
              "relative aspect-[4/3] w-full overflow-hidden rounded-[12px] border bg-[#101010] transition-colors",
              isDragging ? "border-[var(--border-active)]" : "border-[var(--border-subtle)]",
            ].join(" ")}
          >
            <img
              src={selectedImage.previewUrl}
              alt={`Selected input: ${selectedImage.filename}`}
              className={[
                "h-full w-full transition-all duration-200",
                previewCoverMode ? "object-cover" : "object-contain",
              ].join(" ")}
              data-testid="selected-image-preview"
            />

            {/* Preview-only framing & expand controls */}
            <div className="absolute top-3 right-3 flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => setPreviewCoverMode((v) => !v)}
                aria-pressed={previewCoverMode}
                aria-label={
                  previewCoverMode
                    ? "Switch preview to contain original aspect ratio"
                    : "Fill frame preview (preview only; original bytes sent unmodified)"
                }
                title="Preview framing only — original bytes are always sent unmodified for inference"
                className={[
                  "flex h-8 w-8 cursor-pointer items-center justify-center rounded-[8px] border backdrop-blur-sm transition-colors",
                  previewCoverMode
                    ? "border-[var(--border-active)] bg-black/80 text-white"
                    : "border-white/15 bg-black/60 text-neutral-200 hover:bg-black/80",
                ].join(" ")}
              >
                <Crop className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={() => setLightboxOpen(true)}
                aria-label="Inspect full-resolution image preview"
                title="Inspect image"
                className="flex h-8 w-8 cursor-pointer items-center justify-center rounded-[8px] border border-white/15 bg-black/60 text-neutral-200 backdrop-blur-sm transition-colors hover:bg-black/80"
              >
                <Maximize2 className="h-4 w-4" />
              </button>
            </div>

            {previewCoverMode ? (
              <div className="pointer-events-none absolute bottom-2.5 left-2.5 rounded-md border border-white/10 bg-black/70 px-2 py-0.5 text-[11px] text-neutral-300">
                Preview cropped · Full original bytes used for inference
              </div>
            ) : null}
          </div>

          {/* Metadata Pills Row */}
          <div
            className="mt-3.5 grid grid-cols-2 gap-2 sm:flex sm:flex-wrap sm:items-center"
            data-testid="image-metadata-bar"
          >
            <div
              className="surface-chip flex min-w-0 max-w-full items-center gap-1.5 px-2.5 py-1.5 text-[12.5px] text-[var(--text-body)] sm:max-w-[180px]"
              title={selectedImage.filename}
            >
              <ImageIcon className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)]" />
              <span className="truncate font-mono-tech">{selectedImage.filename}</span>
            </div>
            <div className="surface-chip flex items-center gap-1.5 px-2.5 py-1.5 text-[12.5px] text-[var(--text-body)]">
              <Database className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)]" />
              <span className="font-mono-tech">{formatBytes(selectedImage.sizeBytes)}</span>
            </div>
            <div className="surface-chip flex items-center gap-1.5 px-2.5 py-1.5 text-[12.5px] text-[var(--text-body)]">
              <Maximize2 className="h-3.5 w-3.5 shrink-0 text-[var(--text-muted)]" />
              <span className="font-mono-tech">
                {selectedImage.width} × {selectedImage.height}
              </span>
            </div>
            <div className="surface-chip flex items-center justify-center px-3 py-1.5 text-[12.5px] font-medium text-[var(--text-body)]">
              <span className="font-mono-tech">{selectedImage.formatLabel}</span>
            </div>
          </div>
        </div>
      ) : (
        <div
          role="button"
          tabIndex={0}
          onClick={() => fileInputRef.current?.click()}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              fileInputRef.current?.click();
            }
          }}
          data-testid="image-dropzone"
          className={[
            "flex aspect-[4/3] w-full cursor-pointer flex-col items-center justify-center rounded-[12px] border border-dashed px-6 text-center transition-colors duration-150",
            isDragging
              ? "border-[var(--border-active)] bg-[var(--surface-elevated)]"
              : "border-[var(--border)] bg-[var(--surface-inset)] hover:border-[var(--border-highlight)] hover:bg-[var(--surface)]",
          ].join(" ")}
        >
          <div className="mb-3.5 flex h-12 w-12 items-center justify-center rounded-full border border-[var(--border)] bg-[var(--surface-elevated)] text-[var(--text-primary)]">
            <Upload className="h-5 w-5" />
          </div>
          <p className="text-[15px] font-medium text-[var(--text-primary)]">
            Drop an image here or click to browse
          </p>
          <p className="mt-1.5 max-w-[340px] text-[13px] leading-relaxed text-[var(--text-secondary)]">
            Supports JPEG, PNG, WEBP, BMP, and TIFF up to 20 MB. Original bytes are preserved
            without client-side compression.
          </p>
        </div>
      )}

      {/* Sample Gallery Divider & Strip */}
      <div className="mt-5 border-t border-[var(--border-subtle)] pt-4">
        <div className="mb-3 flex items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-[14px] font-medium text-[var(--text-primary)]">
            <LayoutGrid className="h-4 w-4 text-[var(--text-secondary)]" />
            <span>Try a sample</span>
          </div>
          <button
            type="button"
            onClick={nextSample}
            className="inline-flex cursor-pointer items-center gap-1 text-[12.5px] text-[var(--text-secondary)] transition-colors hover:text-[var(--text-primary)]"
          >
            <span>Use a sample image</span>
            <ChevronRight className="h-3.5 w-3.5" />
          </button>
        </div>

        <div className="grid grid-cols-5 gap-2.5" role="list" aria-label="Sample demonstration images">
          {SAMPLE_IMAGES.map((sample) => {
            const isSelected = selectedImage?.sampleId === sample.id;
            const isLoading = loadingSampleId === sample.id;
            return (
              <button
                key={sample.id}
                type="button"
                role="listitem"
                disabled={isLoading}
                onClick={() => void handleSampleSelect(sample)}
                aria-label={`Select sample image: ${sample.title}`}
                aria-pressed={isSelected}
                data-testid={`sample-thumb-${sample.id}`}
                className={[
                  "group relative aspect-[4/3] cursor-pointer overflow-hidden rounded-[8px] border transition-all duration-150",
                  isSelected
                    ? "border-[var(--text-primary)] ring-1 ring-[var(--text-primary)]"
                    : "border-[var(--border-subtle)] hover:border-[var(--border-highlight)]",
                ].join(" ")}
              >
                <img
                  src={sample.url}
                  alt={sample.title}
                  loading="lazy"
                  className="h-full w-full object-cover transition-transform duration-200 group-hover:scale-[1.04]"
                />
                {isLoading ? (
                  <div className="absolute inset-0 flex items-center justify-center bg-black/55 text-[11px] text-white">
                    …
                  </div>
                ) : null}
              </button>
            );
          })}
        </div>
      </div>

      {/* Full-Resolution Lightbox Modal */}
      {lightboxOpen && selectedImage ? (
        <div
          role="dialog"
          aria-modal="true"
          aria-label="Inspect original image"
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/88 p-6"
          onClick={() => setLightboxOpen(false)}
        >
          <button
            type="button"
            onClick={() => setLightboxOpen(false)}
            aria-label="Close image preview"
            className="btn-secondary-charcoal absolute top-5 right-5 flex h-9 w-9 cursor-pointer items-center justify-center"
          >
            <X className="h-4 w-4" />
          </button>
          <div className="max-h-[88vh] max-w-[92vw]" onClick={(e) => e.stopPropagation()}>
            <img
              src={selectedImage.previewUrl}
              alt={selectedImage.filename}
              className="max-h-[82vh] max-w-[90vw] rounded-[12px] border border-[var(--border)] object-contain"
            />
            <p className="font-mono-tech mx-auto mt-2.5 max-w-[90vw] break-all text-center text-[12.5px] text-[var(--text-secondary)]">
              {selectedImage.filename} · {selectedImage.width} × {selectedImage.height} ·{" "}
              {formatBytes(selectedImage.sizeBytes)} · {selectedImage.formatLabel}
            </p>
          </div>
        </div>
      ) : null}
    </section>
  );
};
