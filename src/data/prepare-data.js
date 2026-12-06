import tf from '@tensorflow/tfjs-node';
import { buildEncoder, buildTargetEncoder } from './normalize-data.js';

/**
 * Prepares the input features and expected labels
 * as TensorFlow.js tensors.
 *
 * The encoders are returned too, so new records can be encoded exactly
 * like the training data at prediction time.
 *
 * @param {Array<Object>} data
 * @param {{ target: string, ignore?: string[], numeric?: string[], categorical?: string[] }} dataConfig
 * @returns {{
 *   inputXs: tf.Tensor2D,
 *   outputYs: tf.Tensor2D,
 *   featureEncoder: ReturnType<typeof buildEncoder>,
 *   targetEncoder: ReturnType<typeof buildTargetEncoder>
 * }}
 */
export function prepareTrainingData(data, dataConfig) {
    const { target, ignore, numeric, categorical } = dataConfig;

    // Separate input features from expected outputs.
    const features = data.map(({ [target]: _, ...item }) => item);

    // Encode input features. Undefined options fall back to the encoder defaults.
    const featureEncoder = buildEncoder(features, { ignore, numeric, categorical });
    const normalizedData = featureEncoder.encodeAll(features);

    // Encode expected outputs.
    const targetEncoder = buildTargetEncoder(data, target);
    const encodedLabels = targetEncoder.encodeAll(data);

    const inputXs = tf.tensor2d(normalizedData);
    const outputYs = tf.tensor2d(encodedLabels);

    return { inputXs, outputYs, featureEncoder, targetEncoder };
}