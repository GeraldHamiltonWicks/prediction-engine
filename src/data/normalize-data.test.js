
import test from 'node:test';
import assert from 'node:assert/strict';

import {
    buildEncoder,
    buildTargetEncoder
} from './normalize-data.js';

const people = [
    {
        id: 'Erick',
        idade: 30,
        cor: 'azul',
        localizacao: 'são paulo'
    },
    {
        id: 'Ana',
        idade: 25,
        cor: 'vermelho',
        localizacao: 'rio de janeiro'
    },
    {
        id: 'Carlos',
        idade: 40,
        cor: 'verde',
        localizacao: 'curitiba'
    }
];

test('buildEncoder', async (t) => {
    await t.test('should encode numerical and categorical features', () => {
        const encoder = buildEncoder(people);

        const features = people.map(({ id, ...person }) => person);
        const result = encoder.encodeAll(features);

        const expected = [
            [0.333, 1, 0, 0, 1, 0, 0],
            [0,     0, 1, 0, 0, 1, 0],
            [1,     0, 0, 1, 0, 0, 1]
        ];

        assert.equal(result.length, expected.length);

        result.forEach((row, rowIndex) => {
            assert.equal(row.length, expected[rowIndex].length);

            row.forEach((value, columnIndex) => {
                assert.ok(
                    Math.abs(value - expected[rowIndex][columnIndex]) < 0.001,
                    `Mismatch at row ${rowIndex}, column ${columnIndex}`
                );
            });
        });
    });
});

test('buildTargetEncoder', async (t) => {
    const data = [
        { ...people[0], customerType: 'premium' },
        { ...people[1], customerType: 'medium' },
        { ...people[2], customerType: 'basic' }
    ];

    await t.test('should encode categorical target labels using one-hot encoding', () => {
        const encoder = buildTargetEncoder(data, 'customerType');

        const result = encoder.encodeAll(data);

        const expected = [
            [1, 0, 0], // Erick → Premium
            [0, 1, 0], // Ana → Medium
            [0, 0, 1]  // Carlos → Basic
        ];

        assert.deepEqual(result, expected);
    });
});
