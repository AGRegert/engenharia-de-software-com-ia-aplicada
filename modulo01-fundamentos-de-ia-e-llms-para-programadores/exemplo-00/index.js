import tf from '@tensorflow/tfjs-node';

async function trainModel(inputXs, outputYs) {
    const model = tf.sequential()

    // Primeira camada da rede neural:
    // Entrada: número de posicoes de inputXs
    
    // 80 neuronios: com pouca informação inicial, é interessante termaos mais 
    // neuronios para aprimorar a capacidade de aprendizado da rede.
    
    // Ativação 'ReLU' ajuda a rede a aprender padrões não lineares, mantendo 
    // apenas os dados interessantes. Se a informação que chega à camada não for
    // relevante, ela será descartada pelo ReLU.
    model.add(tf.layers.dense({ units: 80, activation: 'relu', inputShape: [inputXs.shape[1]] }));

    // Segunda camada da rede neural:
    // Saída: número de categorias a serem previstas: premium, medium, basic (outputYs.shape[1])
    // Ativação 'softmax' transforma os valores em probabilidades para cada categoria.
    model.add(tf.layers.dense({ units: outputYs.shape[1], activation: 'softmax' }));

    // Compilando o modelo
    // Otimizador 'adam' ajusta os pesos da rede de forma eficiente.
    // Ajusta os pesos com o histórico de erros e acertos.

    // Loss 'categoricalCrossentropy' 
    // Compara o que o modelo "acha" (os scores de cada categoria) com a 
    // resposta correta fornecida.

    // metrics 'accuracy' mede a proporção de previsões corretas durante o treino.
    model.compile({ optimizer: 'adam', loss: 'categoricalCrossentropy', metrics: ['accuracy'] });
    await model.fit(
        inputXs, 
        outputYs, 
        { 
            verbose: 0, 
            shuffle: true, // embaralha os dados a cada época para diminuir o viés no aprendizado
            epochs: 300, // quantidade de vezes que o modelo verá todo o dataset durante o treino
            callbacks: {
                onEpochEnd: (epoch, logs) => {
                    // console.log(`Epoch ${epoch + 1}: loss = ${logs.loss}, accuracy = ${logs.acc}`);
                }
            }
        }
    );
    return model;
}

async function criaTensorPessoa(pessoa) {
    // Normalizando e one-hot encoding da nova pessoa
    // Ordem: [idade_normalizada, azul, vermelho, verde, São Paulo, Rio, Curitiba]
    const idadeNormalizada = (pessoa.idade - 25) / (40 - 25); // Normalizando entre 25 e 40 anos
    const corAzul = pessoa.cor === "azul" ? 1 : 0;
    const corVermelho = pessoa.cor === "vermelho" ? 1 : 0;
    const corVerde = pessoa.cor === "verde" ? 1 : 0;
    const localSP = pessoa.localizacao === "São Paulo" ? 1 : 0;
    const localRio = pessoa.localizacao === "Rio" ? 1 : 0;
    const localCuritiba = pessoa.localizacao === "Curitiba" ? 1 : 0;

    return [[idadeNormalizada, corAzul, corVermelho, corVerde, localSP, localRio, localCuritiba]];
}

async function predict(model, tensorPessoa) {
    // transformando os dados da nova pessoa em tensor 2D para previsão
    const tfInput = tf.tensor2d(tensorPessoa)
    const prediction = model.predict(tfInput)
    const predArray = await prediction.array()
    return predArray[0].map((prob, index) => ({ prob, index }))
}
// Exemplo de pessoas para treino (cada pessoa com idade, cor e localização)
// const pessoas = [
//     { nome: "Erick", idade: 30, cor: "azul", localizacao: "São Paulo" },
//     { nome: "Ana", idade: 25, cor: "vermelho", localizacao: "Rio" },
//     { nome: "Carlos", idade: 40, cor: "verde", localizacao: "Curitiba" }
// ];

// Vetores de entrada com valores já normalizados e one-hot encoded
// Ordem: [idade_normalizada, azul, vermelho, verde, São Paulo, Rio, Curitiba]
// const tensorPessoas = [
//     [30, 1, 0, 0, 1, 0, 0], // Erick
//     [25, 0, 1, 0, 0, 1, 0], // Ana
//     [40, 0, 0, 1, 0, 0, 1]  // Carlos
// ]

// Usamos apenas os dados numéricos, como a rede neural só entende números.
// tensorPessoasNormalizado corresponde ao dataset de entrada do modelo.
const tensorPessoasNormalizado = [
    [0.33, 1, 0, 0, 1, 0, 0], // Erick
    [0, 0, 1, 0, 0, 1, 0],    // Ana
    [1, 0, 0, 1, 0, 0, 1]     // Carlos
]

// Labels das categorias a serem previstas (one-hot encoded)
// [premium, medium, basic]
const labelsNomes = ["premium", "medium", "basic"]; // Ordem dos labels
const tensorLabels = [
    [1, 0, 0], // premium - Erick
    [0, 1, 0], // medium - Ana
    [0, 0, 1]  // basic - Carlos
];

// Criamos tensores de entrada (xs) e saída (ys) para treinar o modelo
const inputXs = tf.tensor2d(tensorPessoasNormalizado)
const outputYs = tf.tensor2d(tensorLabels)

// inputXs.print();
// outputYs.print();

const model = await trainModel(inputXs, outputYs)

const pessoa = { nome: "Zé", idade: 28, cor: "verde", localizacao: "Curitiba" }
// Normalizando e one-hot encoding da nova pessoa para previsão
const tensorPessoa = await criaTensorPessoa(pessoa);

const prediction = await predict(model, tensorPessoa)
const result = prediction
    .sort((a, b) => b.prob - a.prob)
    .map(p => `${labelsNomes[p.index]}: ${(p.prob * 100).toFixed(2)}%`)
    .join('\n')
console.log(result)
