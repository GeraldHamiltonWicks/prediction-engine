import { createModelArchitecture } from './create-model.js';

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

/**
 * Creates callbacks to monitor training progress.
 *
 * @param {boolean} showLogs
 * @returns {object}
 */
function createTrainingCallbacks(showLogs) {
    if (!showLogs) {
        return {};
    }

    return {
        onEpochEnd: (epoch, logs) => {
            console.log(
                `Epoch: ${epoch + 1} | ` +
                `Loss: ${logs.loss} | ` +
                `Accuracy: ${logs.acc ?? logs.accuracy ?? 'N/A'}`
            );
        }
    };
}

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
    const { modelConfig, trainingConfig, showLogs } = config;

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
        callbacks: {
            ...createTrainingCallbacks(showLogs),
            // User callbacks from trainingConfig.fit.callbacks still work.
            ...trainingConfig.fit?.callbacks
        }
    });

    return model;
}