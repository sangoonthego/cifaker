import type { SampleImageItem } from "@/types/api";

export const SAMPLE_IMAGES: SampleImageItem[] = [
  {
    id: "landscape",
    title: "Mountain landscape",
    filename: "landscape.jpg",
    url: "/samples/landscape.jpg",
    formatLabel: "JPEG",
  },
  {
    id: "architecture",
    title: "European architecture",
    filename: "architecture.jpg",
    url: "/samples/architecture.jpg",
    formatLabel: "JPEG",
  },
  {
    id: "cat-portrait",
    title: "Cat portrait",
    filename: "cat-portrait.jpg",
    url: "/samples/cat-portrait.jpg",
    formatLabel: "JPEG",
  },
  {
    id: "winter-forest",
    title: "Winter forest",
    filename: "winter-forest.jpg",
    url: "/samples/winter-forest.jpg",
    formatLabel: "JPEG",
  },
  {
    id: "lighthouse",
    title: "Coastal lighthouse",
    filename: "lighthouse.jpg",
    url: "/samples/lighthouse.jpg",
    formatLabel: "JPEG",
  },
];

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "—";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function formatPercent(score: number, digits = 1): string {
  return `${(score * 100).toFixed(digits)}%`;
}

export function formatSignedDeltaPp(deltaScore: number, digits = 1): string {
  const pp = deltaScore * 100;
  const sign = pp > 0 ? "+" : "";
  return `${sign}${pp.toFixed(digits)} pp`;
}

export function formatMs(ms: number): string {
  if (!Number.isFinite(ms)) return "—";
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)} s`;
  return `${Math.round(ms)} ms`;
}

export function inferFormatFromFile(file: File): string {
  const mime = (file.type || "").toLowerCase();
  if (mime.includes("jpeg") || mime.includes("jpg")) return "JPEG";
  if (mime.includes("png")) return "PNG";
  if (mime.includes("webp")) return "WEBP";
  if (mime.includes("bmp")) return "BMP";
  if (mime.includes("tiff")) return "TIFF";
  const ext = file.name.split(".").pop()?.toUpperCase();
  if (ext === "JPG") return "JPEG";
  return ext || "IMAGE";
}

export function readImageDimensions(file: File): Promise<{ width: number; height: number; previewUrl: string }> {
  return new Promise((resolve, reject) => {
    const previewUrl = URL.createObjectURL(file);
    const img = new Image();
    img.onload = () => {
      resolve({
        width: img.naturalWidth,
        height: img.naturalHeight,
        previewUrl,
      });
    };
    img.onerror = () => {
      URL.revokeObjectURL(previewUrl);
      reject(new Error("The selected file could not be decoded as a valid image."));
    };
    img.src = previewUrl;
  });
}

export const ACCEPTED_IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"];
export const MAX_CLIENT_FILE_BYTES = 20 * 1024 * 1024;
