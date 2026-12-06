import test from 'node:test';
import assert from 'node:assert/strict';

import { createPredictor } from './index.js';

/**
 * Checks the shape of a prediction result: one entry per label, in the
 * same order as the labels, with probabilities that sum to 1.
 */
function assertValidPredictions(predictions, labels) {
    assert.equal(predictions.length, labels.length);

    predictions.forEach((prediction, index) => {
        assert.equal(prediction.index, index);
        assert.equal(prediction.label, labels[index]);
        assert.ok(Number.isFinite(prediction.prob));
        assert.ok(
            prediction.prob >= 0 && prediction.prob <= 1,
            `Invalid probability: ${prediction.prob}`
        );
    });

    const total = predictions.reduce((sum, p) => sum + p.prob, 0);
    assert.ok(Math.abs(total - 1) < 0.0001, 'Probabilities should sum to 1');
}

test('createPredictor', async (t) => {
    // ------------------------------------------------------------------
    // Example 1: minimal usage. Only the target column is required.
    // ------------------------------------------------------------------
    await t.test('customers: minimal config (only the target column)', async () => {
        const data = [
            { id: 'Erick', idade: 30, cor: 'azul', localizacao: 'são paulo', customerType: 'premium' },
            { id: 'Ana', idade: 25, cor: 'vermelho', localizacao: 'rio de janeiro', customerType: 'medium' },
            { id: 'Carlos', idade: 40, cor: 'verde', localizacao: 'curitiba', customerType: 'basic' }
        ];

        const predictor = await createPredictor({
            data,
            config: {
                showLogs: false,
                dataConfig: { target: 'customerType' }
            }
        });

        try {
            const predictions = await predictor.predict({
                idade: 28,
                cor: 'verde',
                localizacao: 'curitiba'
            });
            console.log('[test] predictions: ', predictions);

            assertValidPredictions(predictions, ['premium', 'medium', 'basic']);
        } finally {
            predictor.dispose();
        }
    });

    // ------------------------------------------------------------------
    // Example 2: different dataset (numbers, boolean, category), custom
    // ignored column and a custom network (2 hidden layers).
    // ------------------------------------------------------------------
    await t.test('products: custom ignore column, hidden layers and epochs', async () => {
        const data = [
            { sku: 1, price: 10, weight: 1.2, category: 'toy', inStock: true, tier: 'low' },
            { sku: 2, price: 200, weight: 8.5, category: 'tool', inStock: false, tier: 'high' },
            { sku: 3, price: 95, weight: 4.1, category: 'tool', inStock: true, tier: 'mid' },
            { sku: 4, price: 15, weight: 0.8, category: 'toy', inStock: true, tier: 'low' }
        ];

        const predictor = await createPredictor({
            data,
            config: {
                showLogs: false,
                dataConfig: { target: 'tier', ignore: ['sku'] },
                modelConfig: {
                    hiddenLayers: [
                        { units: 16, activation: 'relu' },
                        { units: 8, activation: 'relu' }
                    ]
                },
                trainingConfig: { fit: { epochs: 5 } }
            }
        });

        try {
            const predictions = await predictor.predict({
                price: 100,
                weight: 4,
                category: 'tool',
                inStock: true
            });
            console.log('[test] predictions: ', predictions);

            assertValidPredictions(predictions, ['low', 'high', 'mid']);
        } finally {
            predictor.dispose();
        }
    });

    // ------------------------------------------------------------------
    // Example 3: numeric-only features, 2 classes, a numeric-looking code
    // forced to categorical, and a custom optimizer/loss/metrics.
    // ------------------------------------------------------------------
    await t.test('flowers: numeric features, forced categorical column, custom compile options', async () => {
        const data = [
            { id: 'a', sepal: 5.1, petal: 1.4, zone: 1, species: 'setosa' },
            { id: 'b', sepal: 4.9, petal: 1.3, zone: 1, species: 'setosa' },
            { id: 'c', sepal: 7.0, petal: 4.7, zone: 2, species: 'versicolor' },
            { id: 'd', sepal: 6.4, petal: 4.5, zone: 2, species: 'versicolor' }
        ];

        const predictor = await createPredictor({
            data,
            config: {
                showLogs: false,
                dataConfig: {
                    target: 'species',
                    // `zone` is a number, but it is a code, not a quantity.
                    categorical: ['zone']
                },
                trainingConfig: {
                    compile: {
                        optimizer: 'sgd',
                        loss: 'categoricalCrossentropy',
                        metrics: ['accuracy']
                    },
                    fit: { epochs: 10, batchSize: 2 }
                }
            }
        });

        try {
            const predictions = await predictor.predict({ sepal: 6.8, petal: 4.6, zone: 2 });
            console.log('[test] predictions: ', predictions);

            assertValidPredictions(predictions, ['setosa', 'versicolor']);
        } finally {
            predictor.dispose();
        }
    });

    // ------------------------------------------------------------------
    // Example 4: custom onEpochEnd, e.g. to collect the loss curve.
    // ------------------------------------------------------------------
    await t.test('custom onEpochEnd is called once per epoch, even with showLogs false', async () => {
        const data = [
            { id: 1, hours: 2, plan: 'free', churn: 'yes' },
            { id: 2, hours: 40, plan: 'pro', churn: 'no' },
            { id: 3, hours: 5, plan: 'free', churn: 'yes' },
            { id: 4, hours: 35, plan: 'pro', churn: 'no' }
        ];

        const lossHistory = [];

        const predictor = await createPredictor({
            data,
            config: {
                showLogs: false,
                dataConfig: { target: 'churn' },
                trainingConfig: {
                    fit: {
                        epochs: 7,
                        callbacks: {
                            onEpochEnd: (epoch, logs) => lossHistory.push({ epoch, loss: logs.loss })
                        }
                    }
                }
            }
        });

        try {
            assert.equal(lossHistory.length, 7);
            assert.deepEqual(lossHistory.map(entry => entry.epoch), [0, 1, 2, 3, 4, 5, 6]);
            assert.ok(lossHistory.every(entry => Number.isFinite(entry.loss)));

            const predictions = await predictor.predict({ hours: 3, plan: 'free' });
            console.log('[test] predictions: ', predictions);

            assertValidPredictions(predictions, ['yes', 'no']);
        } finally {
            predictor.dispose();
        }
    });

    // ------------------------------------------------------------------
    // Example 5: without a custom callback, the default logger prints one
    // line per epoch (fit.callbacks.onEpochEnd defaults to defaultOnEpochEnd).
    // ------------------------------------------------------------------
    await t.test('default onEpochEnd logs one line per epoch', async (t) => {
        const log = t.mock.method(console, 'log', () => {});

        const predictor = await createPredictor({
            data: [
                { id: 1, x: 0, label: 'a' },
                { id: 2, x: 1, label: 'b' }
            ],
            config: {
                showLogs: false,
                dataConfig: { target: 'label' },
                trainingConfig: { fit: { epochs: 3 } }
            }
        });

        try {
            const epochLines = log.mock.calls.filter(
                call => String(call.arguments[0]).startsWith('Epoch:')
            );

            assert.equal(epochLines.length, 3);
        } finally {
            log.mock.restore();
            predictor.dispose();
        }
    });

    // ------------------------------------------------------------------
    // Validation
    // ------------------------------------------------------------------
    await t.test('should require a target column', async () => {
        await assert.rejects(
            createPredictor({ data: [{ a: 1, b: 'x' }], config: {} }),
            /target is required/
        );
    });
});