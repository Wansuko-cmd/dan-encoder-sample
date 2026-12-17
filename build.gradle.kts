plugins {
    application
    alias(libs.plugins.kotlin.jvm)
    alias(libs.plugins.kotlin.serialization)
    alias(libs.plugins.ktlint)
}

dependencies {
    implementation(libs.knist.network)
    implementation(libs.kotlin.coroutine)
    implementation(libs.serialization.core)
}

application {
    mainClass.set("com.wsr.danencoder.MainKt")
}
