
import test from 'node:test';
import assert from 'node:assert/strict';
import { prepareTrainingData } from './prepare-data.js';

const data = [
    {
        id: 'Erick',
        idade: 30,
        cor: 'azul',
        localizacao: 'são paulo',
        customerType: 'premium'
    },
    {
        id: 'Ana',
        idade: 25,
        cor: 'vermelho',
        localizacao: 'rio de janeiro',
        customerType: 'medium'
    },
    {
        id: 'Carlos',
        idade: 40,
        cor: 'verde',
        localizacao: 'curitiba',
        customerType: 'basic'
    }
];

const dataConfig = {
    target: 'customerType'
};

test('prepareTrainingData', async (t) => {
    await t.test('should return correctly shaped TensorFlow tensors', () => {
        const { inputXs, outputYs } = prepareTrainingData(
            data,
            dataConfig
        );

        try {
            assert.deepEqual(inputXs.shape, [3, 7]);
            assert.deepEqual(outputYs.shape, [3, 3]);

            assert.equal(inputXs.dtype, 'float32');
            assert.equal(outputYs.dtype, 'float32');
        } finally {
            inputXs.dispose();
            outputYs.dispose();
        }
    });
});
