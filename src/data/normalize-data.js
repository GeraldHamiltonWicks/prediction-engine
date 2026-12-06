/**
 * Builds an encoder from a list of generic JSON records.
 *
 * - number fields   -> min-max normalized to [0, 1]
 * - string/boolean  -> one-hot encoded (one column per distinct value)
 * - ignored fields  -> skipped (default: "id")
 *
 * The encoder remembers min/max and categories learned from the training
 * data, so new records (e.g. at prediction time) are encoded the same way.
 *
 * @param {Array<Object>} records
 * @param {{ ignore?: string[], numeric?: string[], categorical?: string[] }} [options]
 *   numeric / categorical override the automatic type detection.
 * @returns {{ featureNames: string[], encode: (record: Object) => number[], encodeAll: (records: Object[]) => number[][] }}
 */
export function buildEncoder(records, options = {}) {
    const { ignore = ['id'], numeric = [], categorical = [] } = options;

    if (!records.length) throw new Error('records must not be empty');

    // Fields are taken from the first record, minus the ignored ones
    const fields = Object.keys(records[0]).filter(f => !ignore.includes(f));

    // Decide each field's type
    const schema = fields.map(field => {
        let type;
        if (numeric.includes(field)) type = 'numeric';
        else if (categorical.includes(field)) type = 'categorical';
        else type = typeof records[0][field] === 'number' ? 'numeric' : 'categorical';

        const values = records.map(r => r[field]);

        if (type === 'numeric') {
            const nums = values.map(Number);
            return { field, type, min: Math.min(...nums), max: Math.max(...nums) };
        }

        // Distinct values, in order of first appearance
        return { field, type, categories: [...new Set(values.map(String))] };
    });

    const featureNames = schema.flatMap(s =>
        s.type === 'numeric'
            ? [s.field]
            : s.categories.map(c => `${s.field}=${c}`)
    );

    function encode(record) {
        return schema.flatMap(s => {
            const value = record[s.field];

            if (s.type === 'numeric') {
                const range = s.max - s.min;
                // Avoid division by zero when every value is the same
                return [range === 0 ? 0 : (Number(value) - s.min) / range];
            }

            // Unknown categories become all zeros
            return s.categories.map(c => (String(value) === c ? 1 : 0));
        });
    }

    return {
        featureNames,
        encode,
        encodeAll: list => list.map(encode)
    };
}

/**
 * Creates an encoder for categorical target labels.
 *
 * @param {Array<object>} data
 * @param {string} target
 * @returns {{
 *   labels: string[],
 *   encode: (value: string) => number[],
 *   encodeAll: (data: Array<object>) => number[][]
 * }}
 */
export function buildTargetEncoder(data, target) {
    const labels = [...new Set(data.map(item => item[target]))];

    function encode(value) {
        const index = labels.indexOf(value);

        if (index === -1) {
            throw new Error(`Unknown target label: ${value}`);
        }

        return labels.map((_, i) => Number(i === index));
    }

    function encodeAll(data) {
        return data.map(item => encode(item[target]));
    }

    return {
        labels,
        encode,
        encodeAll
    };
}


// // ---------------- Example ----------------
// const pessoas = [
//     { id: "1", idade: 30, cor: "azul", localizacao: "São Paulo" },
//     { id: "2", idade: 25, cor: "vermelho", localizacao: "Rio" },
//     { id: "3", idade: 40, cor: "verde", localizacao: "Curitiba" }
// ];

// const encoder = buildEncoder(pessoas);
// console.log(encoder);
// console.log(encoder.featureNames);
// // [ 'idade', 'cor=azul', 'cor=vermelho', 'cor=verde',
// //   'localizacao=São Paulo', 'localizacao=Rio', 'localizacao=Curitiba' ]

// console.log(encoder.encodeAll(pessoas));
// [ [0.333, 1, 0, 0, 1, 0, 0],
//   [0,     0, 1, 0, 0, 1, 0],
//   [1,     0, 0, 1, 0, 0, 1] ]

// // New person at prediction time (same scaling and categories as training)
// console.log(encoder.encode({ idade: 28, cor: "verde", localizacao: "Curitiba" }));
