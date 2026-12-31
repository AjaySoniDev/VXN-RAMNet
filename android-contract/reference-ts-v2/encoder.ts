import { loadTensorflowModel, TensorflowModel } from 'react-native-fast-tflite';
import manifest from '../../assets/model_manifest.json';

export const MODEL_SHA256 = manifest.sha256;
export const EMBEDDING_DIM = manifest.output_dim;

export function l2Normalize(vec: Float32Array | number[]): number[] {
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) sumSq += vec[i] * vec[i];
  const norm = Math.sqrt(sumSq);
  if (!Number.isFinite(norm) || norm <= 1e-8) {
    throw new Error('LiteRT encoder returned degenerate embedding');
  }
  const out = new Array<number>(vec.length);
  for (let i = 0; i < vec.length; i++) out[i] = vec[i] / norm;
  return out;
}

export class LiteRTEncoder {
  private model: TensorflowModel | null = null;
  readonly modelSha256 = MODEL_SHA256;

  async load(): Promise<void> {
    if (this.model) return;
    // Loads bundled assets/efficientnet_b0_embed_fp16.tflite natively via LiteRT
    this.model = await loadTensorflowModel(
      require('../../assets/efficientnet_b0_embed_fp16.tflite')
    );
  }

  isLoaded(): boolean {
    return this.model !== null;
  }

  encode(tensorInput: Float32Array): { embedding: number[]; latencyMs: number } {
    if (!this.model) throw new Error('LiteRT model not loaded yet');
    const t0 = Date.now();
    const outputs = this.model.runSync([tensorInput]);
    const raw = outputs[0] as Float32Array;
    const embedding = l2Normalize(raw);
    return { embedding, latencyMs: Date.now() - t0 };
  }
}
