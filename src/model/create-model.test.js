import test from 'node:test';
import assert from 'node:assert/strict';

import { createModelArchitecture } from './create-model.js';

const shape = { inputFeatures: 7, outputCategories: 3 };

const modelConfig = {
    hiddenLayers: [{ units: 16, activation: 'relu' }],
    outputLayer: { activation: 'softmax' }
};

test('createModelArchitecture', async (t) => {
    await t.test('should derive input and output sizes from the shape, not from the config', () => {
        const model = createModelArchitecture(shape, modelConfig);

        try {
            assert.deepEqual(model.inputs[0].shape, [null, 7]);
            assert.deepEqual(model.outputs[0].shape, [null, 3]);
        } finally {
            model.dispose();
        }
    });

    await t.test('should create one dense layer per hidden layer plus the output layer', () => {
        const model = createModelArchitecture(shape, {
            hiddenLayers: [
                { units: 16, activation: 'relu' },
                { units: 8, activation: 'tanh' }
            ],
            outputLayer: { activation: 'softmax' }
        });

        try {
            const layers = model.layers.map(layer => layer.getConfig());

            assert.equal(layers.length, 3);

            assert.equal(layers[0].units, 16);
            assert.equal(layers[0].activation, 'relu');

            assert.equal(layers[1].units, 8);
            assert.equal(layers[1].activation, 'tanh');

            assert.equal(layers[2].units, 3);
            assert.equal(layers[2].activation, 'softmax');
        } finally {
            model.dispose();
        }
    });

    await t.test('should pass extra options through to tf.layers.dense', () => {
        const model = createModelArchitecture(shape, {
            hiddenLayers: [{ units: 4, activation: 'relu', useBias: false }],
            outputLayer: { activation: 'softmax' }
        });

        try {
            assert.equal(model.layers[0].getConfig().useBias, false);
        } finally {
            model.dispose();
        }
    });

    await t.test('should apply outputLayer options but always use the number of categories as units', () => {
        const model = createModelArchitecture(shape, {
            hiddenLayers: [{ units: 4, activation: 'relu' }],
            outputLayer: { activation: 'sigmoid', units: 999 }
        });

        try {
            const output = model.layers.at(-1).getConfig();

            assert.equal(output.activation, 'sigmoid');
            assert.equal(output.units, 3);
        } finally {
            model.dispose();
        }
    });

    await t.test('should work without hidden layers', () => {
        const model = createModelArchitecture(shape, {
            hiddenLayers: [],
            outputLayer: { activation: 'softmax' }
        });

        try {
            assert.equal(model.layers.length, 1);
            assert.deepEqual(model.inputs[0].shape, [null, 7]);
            assert.deepEqual(model.outputs[0].shape, [null, 3]);
        } finally {
            model.dispose();
        }
    });

    await t.test('should not mutate the layer configs it receives', () => {
        const hiddenLayers = [{ units: 4, activation: 'relu' }];

        const model = createModelArchitecture(shape, { hiddenLayers });

        try {
            assert.deepEqual(hiddenLayers, [{ units: 4, activation: 'relu' }]);
        } finally {
            model.dispose();
        }
    });
});