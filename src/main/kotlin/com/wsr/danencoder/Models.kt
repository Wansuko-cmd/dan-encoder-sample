package com.wsr.danencoder

import com.wsr.knist.network.Network
import com.wsr.knist.network.create
import com.wsr.knist.network.initializer.He
import com.wsr.knist.network.initializer.Xavier
import com.wsr.knist.network.optimizer.Optimizer
import com.wsr.knist.network.output.softmax.softmaxWithLoss
import com.wsr.knist.network.port
import com.wsr.knist.network.process.compute.affine.affine
import com.wsr.knist.network.process.compute.attention.attention
import com.wsr.knist.network.process.compute.bias.d1.bias
import com.wsr.knist.network.process.compute.bias.d2.bias
import com.wsr.knist.network.process.compute.function.relu.reLU
import com.wsr.knist.network.process.compute.function.relu.swish
import com.wsr.knist.network.process.compute.norm.layer.d2.layerNorm
import com.wsr.knist.network.process.compute.position.positionEmbedding
import com.wsr.knist.network.process.compute.scale.d2.scale
import com.wsr.knist.network.process.compute.skip.skip
import com.wsr.knist.network.process.reshape.broadcast.broadcastToD2
import com.wsr.knist.network.process.reshape.gad.globalAverageToD1
import com.wsr.knist.network.process.reshape.token.tokenEmbedding

private const val DAN_EMBEDDING_SIZE = 128
private const val DAN_HIDDEN_SIZE = 128

private const val ENCODER_LAYERS = 4
private const val ENCODER_HEADS = 4
private const val ENCODER_HIDDEN_SIZE = 128

typealias Classifier = Network.Src1.Sink1<List<String>, List<Int>>

fun createDan(
    vocab: List<String>,
    numClasses: Int,
    optimizer: Optimizer,
    seed: Int,
): Classifier {
    val words = WordsD1(i = MAX_LENGTH, words = vocab)
    return Network.create(
        port = port(words),
        optimizer = optimizer,
        initializer = He(seed = seed),
    ) { input ->
        input
            .tokenEmbedding(vocabSize = words.vocabSize, tokenSize = DAN_EMBEDDING_SIZE)
            .globalAverageToD1(
                axis = 0,
                biases = { mask(input.broadcastToD2(axis = 1, size = DAN_EMBEDDING_SIZE), WordsD1.PAD_INDEX.toFloat()) },
            )
            .affine(neuron = DAN_HIDDEN_SIZE).bias().reLU()
            .affine(neuron = DAN_HIDDEN_SIZE).bias().reLU()
            .affine(neuron = DAN_HIDDEN_SIZE).bias().reLU()
            .affine(neuron = numClasses).bias()
            .softmaxWithLoss(converter = { ClassConverter(numClasses) })
    }
}

fun createEncoder(
    vocab: List<String>,
    numClasses: Int,
    optimizer: Optimizer,
    seed: Int,
): Classifier {
    val words = WordsD1(i = MAX_LENGTH, words = vocab)
    return Network.create(
        port = port(words),
        optimizer = optimizer,
        initializer = Xavier(seed = seed),
    ) { input ->
        input
            .tokenEmbedding(vocabSize = words.vocabSize, tokenSize = ENCODER_HIDDEN_SIZE)
            .positionEmbedding()
            .repeat(ENCODER_LAYERS) {
                this
                    .skip {
                        this
                            .layerNorm(axis = 1).scale(axis = 1).bias(axis = 1)
                            .attention(numOfHeads = ENCODER_HEADS, biases = { mask(input, WordsD1.PAD_INDEX.toFloat()) })
                    }
                    .skip {
                        this
                            .layerNorm(axis = 1).scale(axis = 1).bias(axis = 1)
                            .affine(neuron = ENCODER_HIDDEN_SIZE * 4).bias(axis = 1).swish()
                            .affine(neuron = ENCODER_HIDDEN_SIZE).bias(axis = 1)
                    }
            }
            .layerNorm(axis = 1).scale(axis = 1).bias(axis = 1)
            .globalAverageToD1(
                axis = 0,
                biases = { mask(input.broadcastToD2(axis = 1, size = ENCODER_HIDDEN_SIZE), WordsD1.PAD_INDEX.toFloat()) },
            )
            .affine(neuron = numClasses).bias()
            .softmaxWithLoss(converter = { ClassConverter(numClasses) })
    }
}
