import tf from '@tensorflow/tfjs-node';

/**
 * Creates the sequential neural network architecture.
 *
 * Input and output sizes come from the data (encoded feature count and
 * number of target labels); everything else comes from `modelConfig`.
 *
 * @param {{ inputFeatures: number, outputCategories: number }} shape
 * @param {{
 *   hiddenLayers: Array<object>,
 *   outputLayer?: object
 * }} modelConfig  Layer objects are passed to tf.layers.dense as-is.
 * @returns {tf.Sequential}
 */
export function createModelArchitecture({ inputFeatures, outputCategories }, modelConfig) {
    const { hiddenLayers = [], outputLayer = {} } = modelConfig;

    const model = tf.sequential();

    hiddenLayers.forEach((layerConfig, index) => {
        model.add(tf.layers.dense({
            ...layerConfig,
            // Only the first layer needs to know the input size.
            ...(index === 0 && { inputShape: [inputFeatures] })
        }));
    });

    model.add(tf.layers.dense({
        // With no hidden layers the output layer is the first layer.
        ...(hiddenLayers.length === 0 && { inputShape: [inputFeatures] }),
        ...outputLayer,
        units: outputCategories
    }));

    return model;
}