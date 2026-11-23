export const BINS = 64;

/** Luminance histogram (Rec. 601 weights) with ``BINS`` bins, normalised so the tallest bin is 1. */
export function luminanceHistogram(rgba: Uint8ClampedArray, bins = BINS): number[] {
  if (rgba.length % 4 !== 0) throw new Error("RGBA data length must be a multiple of 4");
  const counts = new Array<number>(bins).fill(0);
  for (let i = 0; i < rgba.length; i += 4) {
    const luma = 0.299 * (rgba[i] as number) + 0.587 * (rgba[i + 1] as number) + 0.114 * (rgba[i + 2] as number);
    const bin = Math.min(bins - 1, Math.floor((luma / 256) * bins));
    counts[bin] = (counts[bin] as number) + 1;
  }
  const peak = Math.max(...counts, 1);
  return counts.map((c) => c / peak);
}

/** Loads an image and returns its luminance histogram, sampled on a downscaled canvas. */
export async function histogramFromUrl(url: string, maxSide = 256): Promise<number[]> {
  const image = new Image();
  image.crossOrigin = "anonymous";
  image.src = url;
  await image.decode();
  const scale = Math.min(1, maxSide / Math.max(image.naturalWidth, image.naturalHeight));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(image.naturalWidth * scale));
  canvas.height = Math.max(1, Math.round(image.naturalHeight * scale));
  const context = canvas.getContext("2d", { willReadFrequently: true });
  if (!context) throw new Error("Canvas is not available");
  context.drawImage(image, 0, 0, canvas.width, canvas.height);
  return luminanceHistogram(context.getImageData(0, 0, canvas.width, canvas.height).data);
}
