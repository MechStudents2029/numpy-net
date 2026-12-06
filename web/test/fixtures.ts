import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import type { ExportedModel } from "../src/net.ts";

const pub = (name: string) => fileURLToPath(new URL(`../public/${name}`, import.meta.url));

export interface Sample {
  index: number;
  label: number;
  pixels: number[];
  hidden: number[][];
  logits: number[];
  probs: number[];
  pred: number;
}

export const model: ExportedModel = JSON.parse(readFileSync(pub("model.json"), "utf8"));
export const samples: Sample[] = JSON.parse(readFileSync(pub("samples.json"), "utf8")).samples;
export const toInput = (s: Sample) => s.pixels.map((p) => p / 255);
