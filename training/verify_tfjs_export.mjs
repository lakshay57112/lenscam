// Check that TensorFlow.js loads the exported emotion model and predicts what Keras predicted.
//
//   cd training && npm install && node verify_tfjs_export.mjs ../web/models/emotion results/parity_samples.json
//
// parity_samples.json is written by train_emotion.py: a few test images and Keras's outputs for them.
import { readFile } from "node:fs/promises";
import path from "node:path";
import * as tf from "@tensorflow/tfjs";

const [modelDir = "../web/models/emotion", samplesPath = "results/parity_samples.json"] = process.argv.slice(2);
const TOLERANCE = 1e-4;

const modelJson = JSON.parse(await readFile(path.join(modelDir, "model.json"), "utf8"));
const group = modelJson.weightsManifest[0];
const buffers = await Promise.all(group.paths.map((p) => readFile(path.join(modelDir, p))));
const joined = Buffer.concat(buffers);
const weightData = joined.buffer.slice(joined.byteOffset, joined.byteOffset + joined.byteLength);

const model = await tf.loadLayersModel({
  load: async () => ({
    modelTopology: modelJson.modelTopology,
    weightSpecs: group.weights,
    weightData,
    format: modelJson.format,
    generatedBy: modelJson.generatedBy,
    convertedBy: modelJson.convertedBy,
  }),
});

const samples = JSON.parse(await readFile(samplesPath, "utf8"));
const input = tf.tensor(samples.inputs);
const got = await model.predict(input).array();

let maxDiff = 0;
let sameTop = 0;
got.forEach((row, i) => {
  const want = samples.expected[i];
  row.forEach((v, j) => { maxDiff = Math.max(maxDiff, Math.abs(v - want[j])); });
  if (row.indexOf(Math.max(...row)) === want.indexOf(Math.max(...want))) sameTop += 1;
});

console.log(`TensorFlow.js ${tf.version.tfjs}: ${got.length} images, max difference ${maxDiff.toExponential(2)}, ` +
  `same top emotion for ${sameTop}/${got.length}`);
if (maxDiff > TOLERANCE || sameTop !== got.length) {
  console.error("Mismatch between Keras and TensorFlow.js outputs.");
  process.exit(1);
}
