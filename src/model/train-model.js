import tf from '@tensorflow/tfjs-node';
import { createModelArchitecture } from './create-model.js';
import { isBoolean, isNotUndefined } from 'type-guards-ts'

const defaultShowLogs = true;

const defaultTrainingConfig = {
    modelCompileArgs: {
        optimizerConfig: tf.train.adam(),
        lossConfig: 'categoricalCrossentropy',
        metrics: ['accuracy']
    },
    modelFitArgs: {
        epochs: 100,
        shuffle: true,
        verbose: 0
    },
};

// ============================================
// 3. CONFIGURAÇÃO DO TREINAMENTO
// ============================================

/**
 * Returns the optimizer configuration.
 *
 * @returns {tf.Optimizer}
 */
function getOptimizerConfig(trainingConfig) {
    return trainingConfig?.modelCompileArgs?.optimizerConfig ?? defaultTrainingConfig.modelCompileArgs.optimizerConfig;
}

/**
 * Returns the loss function configuration.
 *
 * @returns {string}
 */
function getLossConfig(trainingConfig) {
    return trainingConfig?.modelCompileArgs?.lossConfig ?? defaultTrainingConfig.modelCompileArgs.lossConfig;
}

function getMetricsConfig(trainingConfig) {
    return trainingConfig?.modelCompileArgs?.metrics ?? defaultTrainingConfig.modelCompileArgs.metrics;
}

/**
 * Compiles the neural network with its optimizer,
 * loss function, and evaluation metrics.
 *
 * @param {tf.Sequential} model
 * @returns {void}
 */
function compileModel(model, trainingConfig) {
    model.compile({
        optimizer: getOptimizerConfig(trainingConfig),
        loss: getLossConfig(trainingConfig),
        metrics: getMetricsConfig(trainingConfig)
    });
}

// ============================================
// 4. MONITORAMENTO DO TREINAMENTO
// ============================================

/**
 * Creates callbacks to monitor training progress.
 *
 * @returns {object}
 */
function createTrainingCallbacks(config) {
    const showLogs = isBoolean(config?.showLogs) ? config.showLogs : defaultShowLogs;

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

// ============================================
// 5. TREINAMENTO DO MODELO
// ============================================

/**
 * Trains the neural network using the provided tensors.
 *
 * @param {tf.Tensor2D} inputXs
 * @param {tf.Tensor2D} outputYs
 * @returns {Promise<tf.Sequential>}
 */
export async function trainModel(inputXs, outputYs, config) {
    const trainingConfig = isNotUndefined(config?.trainingConfig) ? config?.trainingConfig : defaultTrainingConfig;

    const model = createModelArchitecture();
    compileModel(model, trainingConfig);

    await model.fit(inputXs, outputYs, {
        ...defaultTrainingConfig.modelFitArgs,
        callbacks: createTrainingCallbacks(trainingConfig)
    });

    return model;
}