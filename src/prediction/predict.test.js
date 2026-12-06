import test from 'node:test';
import assert from 'node:assert/strict';
import tf from '@tensorflow/tfjs-node';

import { runPrediction } from './predict.js';

const targetEncoder = { labels: ['premium', 'medium', 'basic'] };

/**
 * Stubs a model whose predict() returns the given probabilities and records
 * the input it received.
 */
function stubModel(probabilities) {
    const model = {
        receivedInput: null,
        predict(input) {
            model.receivedInput = input.arraySync();
            return tf.tensor2d([probabilities]);
        }
    };

    return model;
}

test('runPrediction', async (t) => {
    await t.test('should return one entry per label with prob, index and label', async () => {
        const model = stubModel([0.2, 0.3, 0.5]);
        const featureEncoder = { encode: () => [1, 0, 0] };

        const result = await runPrediction(model, { any: 'record' }, { featureEncoder, targetEncoder });

        assert.equal(result.length, 3);

        assert.deepEqual(result.map(({ index }) => index), [0, 1, 2]);
        assert.deepEqual(result.map(({ label }) => label), ['premium', 'medium', 'basic']);

        [0.2, 0.3, 0.5].forEach((expected, i) => {
            assert.ok(Math.abs(result[i].prob - expected) < 0.0001);
        });
    });

    await t.test('should encode the record with the feature encoder and feed it to the model', async () => {
        const model = stubModel([0.5, 0.25, 0.25]);
        const record = { idade: 28, cor: 'verde' };
        const seen = [];

        const featureEncoder = {
            encode: (received) => {
                seen.push(received);
                return [0.1, 0.2, 0.3, 0.4];
            }
        };

        await runPrediction(model, record, { featureEncoder, targetEncoder });

        assert.deepEqual(seen, [record]);

        // The model receives a 1 x N batch with the encoded values.
        assert.equal(model.receivedInput.length, 1);
        model.receivedInput[0].forEach((value, i) => {
            assert.ok(Math.abs(value - [0.1, 0.2, 0.3, 0.4][i]) < 0.0001);
        });
    });

    await t.test('should return entries in label order, not sorted by probability', async () => {
        const model = stubModel([0.1, 0.1, 0.8]);
        const featureEncoder = { encode: () => [0] };

        const result = await runPrediction(model, {}, { featureEncoder, targetEncoder });

        assert.deepEqual(result.map(({ label }) => label), ['premium', 'medium', 'basic']);
    });

    await t.test('should dispose the input and prediction tensors', async () => {
        const model = stubModel([0.2, 0.3, 0.5]);
        const featureEncoder = { encode: () => [1, 0, 0] };

        const before = tf.memory().numTensors;

        await runPrediction(model, {}, { featureEncoder, targetEncoder });

        assert.equal(tf.memory().numTensors, before);
    });

    await t.test('should dispose the input tensor when the model throws', async () => {
        const model = {
            predict() {
                throw new Error('predict failed');
            }
        };
        const featureEncoder = { encode: () => [1, 0, 0] };

        const before = tf.memory().numTensors;

        await assert.rejects(
            runPrediction(model, {}, { featureEncoder, targetEncoder }),
            /predict failed/
        );

        assert.equal(tf.memory().numTensors, before);
    });

    await t.test('should reject when the feature encoder throws', async () => {
        const model = stubModel([0.2, 0.3, 0.5]);
        const featureEncoder = {
            encode: () => {
                throw new Error('encode failed');
            }
        };

        await assert.rejects(
            runPrediction(model, {}, { featureEncoder, targetEncoder }),
            /encode failed/
        );
    });

    await t.test('should work with a real trained-shape model', async () => {
        const model = tf.sequential();
        model.add(tf.layers.dense({ inputShape: [3], units: 3, activation: 'softmax' }));

        const featureEncoder = { encode: () => [0.5, 0, 1] };

        try {
            const result = await runPrediction(model, {}, { featureEncoder, targetEncoder });
            const total = result.reduce((sum, { prob }) => sum + prob, 0);

            assert.equal(result.length, 3);
            assert.ok(Math.abs(total - 1) < 0.0001, 'Probabilities should sum to 1');
        } finally {
            model.dispose();
        }
    });
});