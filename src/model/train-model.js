import { createModelArchitecture } from './create-model.js';

// ============================================
// 3. CONFIGURAÇÃO DO TREINAMENTO
// ============================================

/**
 * Compiles the neural network with the options from
 * `trainingConfig.compile` (optimizer, loss, metrics...).
 *
 * @param {tf.Sequential} model
 * @param {object} compileConfig
 * @returns {void}
 */
function compileModel(model, compileConfig) {
    model.compile(compileConfig);
}

// ============================================
// 5. TREINAMENTO DO MODELO
// ============================================

/**
 * Trains a neural network using the provided tensors.
 *
 * The network size is derived from the tensors, and every other option
 * comes from the resolved config (see config/default-config.js).
 *
 * @param {tf.Tensor2D} inputXs
 * @param {tf.Tensor2D} outputYs
 * @param {object} config  Resolved config (see resolveConfig).
 * @returns {Promise<tf.Sequential>}
 */
export async function trainModel(inputXs, outputYs, config) {
    const { modelConfig, trainingConfig } = config;

    const model = createModelArchitecture(
        {
            inputFeatures: inputXs.shape[1],
            outputCategories: outputYs.shape[1]
        },
        modelConfig
    );

    compileModel(model, trainingConfig.compile);

    await model.fit(inputXs, outputYs, {
        ...trainingConfig.fit,
    });

    return model;
}