import test from 'node:test';
import assert from 'node:assert/strict';
import tf from '@tensorflow/tfjs-node';

import { trainModel } from './train-model.js';
import { resolveConfig } from '../config/default-config.js';

/**
 * Builds a resolved config for tests, silencing the default epoch logger.
 */
function buildConfig(overrides = {}) {
    return resolveConfig({
        showLogs: false,
        dataConfig: { target: 'y' },
        ...overrides,
        trainingConfig: {
            ...overrides.trainingConfig,
            fit: {
                epochs: 2,
                ...overrides.trainingConfig?.fit,
                callbacks: {
                    onEpochEnd: () => {},
                    ...overrides.trainingConfig?.fit?.callbacks
                }
            }
        }
    });
}

// 4 samples, 3 features, 2 classes
const makeTensors = () => ({
    inputXs: tf.tensor2d([
        [0, 1, 0],
        [1, 0, 0],
        [0, 0, 1],
        [1, 1, 0]
    ]),
    outputYs: tf.tensor2d([
        [1, 0],
        [0, 1],
        [1, 0],
        [0, 1]
    ])
});

test('trainModel', async (t) => {
    await t.test('should return a model sized from the tensors', async () => {
        const { inputXs, outputYs } = makeTensors();
        const model = await trainModel(inputXs, outputYs, buildConfig());

        try {
            assert.deepEqual(model.inputs[0].shape, [null, 3]);
            assert.deepEqual(model.outputs[0].shape, [null, 2]);
        } finally {
            model.dispose();
            inputXs.dispose();
            outputYs.dispose();
        }
    });

    await t.test('should build the network from modelConfig', async () => {
        const { inputXs, outputYs } = makeTensors();
        const config = buildConfig({
            modelConfig: {
                hiddenLayers: [
                    { units: 6, activation: 'relu' },
                    { units: 4, activation: 'relu' }
                ]
            }
        });

        const model = await trainModel(inputXs, outputYs, config);

        try {
            // 2 hidden layers + the output layer
            assert.equal(model.layers.length, 3);
        } finally {
            model.dispose();
            inputXs.dispose();
            outputYs.dispose();
        }
    });

    await t.test('should compile the model with trainingConfig.compile', async () => {
        const { inputXs, outputYs } = makeTensors();
        const config = buildConfig({
            trainingConfig: {
                compile: { optimizer: 'sgd', loss: 'meanSquaredError', metrics: ['accuracy'] }
            }
        });

        const model = await trainModel(inputXs, outputYs, config);

        try {
            assert.equal(model.loss, 'meanSquaredError');
        } finally {
            model.dispose();
            inputXs.dispose();
            outputYs.dispose();
        }
    });

    await t.test('should train for trainingConfig.fit.epochs and call onEpochEnd each epoch', async () => {
        const { inputXs, outputYs } = makeTensors();
        const epochs = [];

        const config = buildConfig({
            trainingConfig: {
                fit: {
                    epochs: 5,
                    callbacks: {
                        onEpochEnd: (epoch, logs) => epochs.push({ epoch, loss: logs.loss })
                    }
                }
            }
        });

        const model = await trainModel(inputXs, outputYs, config);

        try {
            assert.deepEqual(epochs.map(entry => entry.epoch), [0, 1, 2, 3, 4]);
            assert.ok(epochs.every(entry => Number.isFinite(entry.loss)));
        } finally {
            model.dispose();
            inputXs.dispose();
            outputYs.dispose();
        }
    });

    await t.test('should produce a model that outputs probabilities for each label', async () => {
        const { inputXs, outputYs } = makeTensors();
        const model = await trainModel(inputXs, outputYs, buildConfig());

        const input = tf.tensor2d([[0, 1, 0]]);
        const output = model.predict(input);

        try {
            const [probabilities] = await output.array();
            const total = probabilities.reduce((sum, value) => sum + value, 0);

            assert.equal(probabilities.length, 2);
            assert.ok(Math.abs(total - 1) < 0.0001, 'Probabilities should sum to 1');
        } finally {
            input.dispose();
            output.dispose();
            model.dispose();
            inputXs.dispose();
            outputYs.dispose();
        }
    });

    await t.test('should not dispose the training tensors', async () => {
        const { inputXs, outputYs } = makeTensors();
        const model = await trainModel(inputXs, outputYs, buildConfig());

        try {
            assert.equal(inputXs.isDisposed, false);
            assert.equal(outputYs.isDisposed, false);
        } finally {
            model.dispose();
            inputXs.dispose();
            outputYs.dispose();
        }
    });
});