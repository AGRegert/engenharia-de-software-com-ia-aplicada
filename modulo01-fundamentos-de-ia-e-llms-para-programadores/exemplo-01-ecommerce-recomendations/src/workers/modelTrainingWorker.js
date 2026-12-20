import 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.min.js';
import { workerEvents } from '../events/constants.js';

console.log('Model training worker initialized');
let _globalCtx = {};
let _model = {};

// Ordem de importancia de cada atributo na recomendação
const WEIGHTS = {
    category: 0.4,
    color: 0.3,
    price: 0.2,
    age: 0.1
};

const normalize = (value, min, max) => (value - min) / ((max - min) || 1);

function makeContext(products, users) {
    const ages = users.map(u => u.age);
    const prices = products.map(p => p.price);

    const minAge = Math.min(...ages);
    const maxAge = Math.max(...ages);

    const colors = [...new Set(products.map(p => p.color))]

    const colorIndex = Object.fromEntries(
        colors.map((color, index) => [color, index])
    )

    const categories = [...new Set(products.map(p => p.category))];

    const categoryIndex = Object.fromEntries(
        categories.map((category, index) => [category, index])
    )

    // Computar a média de idade dos usuarios por produto comprado
    const midAge = (minAge + maxAge) / 2;
    const ageSums = {}
    const ageCounts = {}

    users.forEach(user => {
        (user.purchases.forEach(purchase => {
            ageSums[purchase.name] = (ageSums[purchase.name] || 0) + user.age;
            ageCounts[purchase.name] = (ageCounts[purchase.name] || 0) + 1;
        }))
    })

    const normalizedAvgAgeBySoldProduct = Object.fromEntries(
        products.map(product => {
            const avg = ageCounts[product.name] ?
                ageSums[product.name] / ageCounts[product.name] : midAge;

            return [product.name, normalize(avg, minAge, maxAge)]
        })
    );

    const numCategories = categories.length;
    const numColors = colors.length;
    const minPrice = Math.min(...prices);
    const maxPrice = Math.max(...prices);

    return {
        products,
        users,
        colorIndex,
        categoryIndex,
        minAge,
        maxAge,
        minPrice,
        maxPrice,
        numCategories,
        numColors,
        dimentions: 2 + numCategories + numColors,
        normalizedAvgAgeBySoldProduct
    }

}

const oneHotWeight = (index, length, weight) =>
    tf.oneHot(index, length).cast('float32').mul(weight);

function encodeProduct(product, context) {
    const price = tf.tensor1d([
        normalize(
            product.price,
            context.minPrice,
            context.maxPrice
        ) * WEIGHTS.price]);

    const age = tf.tensor1d([
        (
            context.normalizedAvgAgeBySoldProduct[product.name] ?? 0.5
        ) * WEIGHTS.age
    ]);

    const category = oneHotWeight(
        context.categoryIndex[product.category],
        context.numCategories,
        WEIGHTS.category
    );

    const color = oneHotWeight(
        context.colorIndex[product.color],
        context.numColors,
        WEIGHTS.color
    );

    return tf.concat([price, age, color, category]);
}

function encodeUser(user, context) {
    if (user.purchases.length) {
        return tf.stack(
            user.purchases.map(
                product => encodeProduct(product, context)
            ))
            .mean(0)
            .reshape([1, context.dimentions])
    }

    return tf.concat1d(
        [
            tf.zeros([1]),
            tf.tensor1d([normalize(user.age, context.minAge, context.maxAge) * WEIGHTS.age]),
            tf.zeros([context.numCategories]),
            tf.zeros([context.numColors])
        ]
    ).reshape([1, context.dimentions]);
}

function createTrainingData(context) {
    const inputs = [];
    const labels = [];
    context.users
    .filter(user => user.purchases && user.purchases.length > 0)
    .forEach(user => {
        const userVector = encodeUser(user, context).dataSync();
        context.products.forEach(product => {
            const productVector = encodeProduct(product, context).dataSync();
            const label = user.purchases.some(
                p => p.name === product.name ? 1 : 0
            );

            inputs.push([...userVector, ...productVector]);
            labels.push(label);
        });
    })

    return {
        xs: tf.tensor2d(inputs),
        ys: tf.tensor2d(labels, [labels.length, 1]),
        inputDimension: context.dimentions * 2
        // dimensão = userVector + productVector
    }
}

async function configureAndTrainNeuralNetwork(trainingData) {
    const model = tf.sequential();
    model.add(tf.layers.dense({ inputShape: [trainingData.inputDimension], units: 128, activation: 'relu' }));
    model.add(tf.layers.dense({ units: 64, activation: 'relu' }));
    model.add(tf.layers.dense({ units: 32, activation: 'relu' }));
    model.add(tf.layers.dense({ units: 1, activation: 'sigmoid' }));

    model.compile({
        optimizer: tf.train.adam(0.01),
        loss: 'binaryCrossentropy',
        metrics: ['accuracy']
    });

    model.fit(trainingData.xs, trainingData.ys, {
        epochs: 100,
        batchSize: 16,
        shuffle: true,
        callbacks: {
            onEpochEnd: (epoch, logs) => {
                postMessage({
                    type: workerEvents.trainingLog,
                    epoch: epoch,
                    loss: logs.loss,
                    accuracy: logs.acc
                });
            }
        }
    });

    return model;
}

async function trainModel({ users }) {
    console.log('Training model with users:', users)

    postMessage({ type: workerEvents.progressUpdate, progress: { progress: 50 } });

    const products = await fetch('/data/products.json').then(res => res.json());

    const context = makeContext(products, users);
    context.productVectors = products.map(product => {
        return {
            name: product.name,
            meta: { ...product },
            vector: encodeProduct(product, context).dataSync()
        }
    });

    _globalCtx = context;

    const trainingData = createTrainingData(context);
    _model = await configureAndTrainNeuralNetwork(trainingData);

    postMessage({
        type: workerEvents.trainingLog,
        epoch: 1,
        loss: 1,
        accuracy: 1
    });

    setTimeout(() => {
        postMessage({ type: workerEvents.progressUpdate, progress: { progress: 100 } });
        postMessage({ type: workerEvents.trainingComplete });
    }, 1000);
}

function recommend(user, ctx) {
    if (!_model) return;

    const userVector = encodeUser(user, ctx).dataSync();
    const inputs = ctx.productVectors.map(({vector}) => {
        return [...userVector, ...vector]
    });

    const inputTensor = tf.tensor2d(inputs);
    const predictions = _model.predict(inputTensor);
    const scores = predictions.dataSync();
    const recommendations = ctx.productVectors.map((product, index) => {
        return {
            ...product.meta,
            name: product.meta.name, 
            score: scores[index]
       }
    });
    const sortedRecommendations = recommendations.sort((a, b) => b.score - a.score);
    debugger;
    console.log('will recommend for user:', user)
    postMessage({
        type: workerEvents.recommend,
        user,
        recommendations: sortedRecommendations
    });
}


const handlers = {
    [workerEvents.trainModel]: trainModel,
    [workerEvents.recommend]: d => recommend(d.user, _globalCtx),
};

self.onmessage = e => {
    const { action, ...data } = e.data;
    if (handlers[action]) handlers[action](data);
};
