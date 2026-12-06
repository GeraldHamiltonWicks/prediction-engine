import tf from '@tensorflow/tfjs-node';

const MODEL_CONFIG = {
    inputFeatures: 7,
    hiddenNeurons: 80,
    outputCategories: 3
};

const ACTIVATION_FUNCTIONS = {
    hidden: 'relu',
    output: 'softmax'
};

// ============================================
// 2. CRIAÇÃO DA ARQUITETURA DA REDE
// ============================================

/**
 * Creates the hidden layer of the neural network.
 *
 * @returns {tf.layers.Layer}
 */
function createHiddenLayer() {
    return tf.layers.dense({
        inputShape: [MODEL_CONFIG.inputFeatures],
        units: MODEL_CONFIG.hiddenNeurons,
        activation: ACTIVATION_FUNCTIONS.hidden
    });
}

/**
 * Creates the output layer of the neural network.
 *
 * @returns {tf.layers.Layer}
 */
function createOutputLayer() {
    return tf.layers.dense({
        units: MODEL_CONFIG.outputCategories,
        activation: ACTIVATION_FUNCTIONS.output
    });
}

/**
 * Creates the sequential neural network architecture.
 *
 * @returns {tf.Sequential}
 */
export function createModelArchitecture() {
    const model = tf.sequential();

    model.add(createHiddenLayer());
    model.add(createOutputLayer());

    return model;
}