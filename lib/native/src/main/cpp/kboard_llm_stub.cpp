#include <jni.h>
#include <limits>
#include <vector>

extern "C" {

JNIEXPORT jboolean JNICALL
Java_org_florisboard_libnative_KBoardLlmNative_nativeIsAvailable(JNIEnv *, jclass) {
    return JNI_FALSE;
}

JNIEXPORT jlong JNICALL
Java_org_florisboard_libnative_KBoardLlmNative_nativeLoadModel(JNIEnv *, jclass, jstring, jint, jint) {
    return 0;
}

JNIEXPORT void JNICALL
Java_org_florisboard_libnative_KBoardLlmNative_nativeUnloadModel(JNIEnv *, jclass, jlong) {}

JNIEXPORT jfloat JNICALL
Java_org_florisboard_libnative_KBoardLlmNative_nativeEvalContext(JNIEnv *, jclass, jlong, jstring) {
    return -1.0f;
}

JNIEXPORT jobjectArray JNICALL
Java_org_florisboard_libnative_KBoardLlmNative_nativeGetTopNextWords(JNIEnv * env, jclass, jlong, jint) {
    return env->NewObjectArray(0, env->FindClass("java/lang/String"), nullptr);
}

JNIEXPORT jfloatArray JNICALL
Java_org_florisboard_libnative_KBoardLlmNative_nativeScoreWords(JNIEnv * env, jclass, jlong, jobjectArray jwords) {
    jsize count = jwords ? env->GetArrayLength(jwords) : 0;
    jfloatArray out = env->NewFloatArray(count);
    std::vector<jfloat> nans(static_cast<size_t>(count), std::numeric_limits<float>::quiet_NaN());
    if (count > 0) env->SetFloatArrayRegion(out, 0, count, nans.data());
    return out;
}

JNIEXPORT jintArray JNICALL
Java_org_florisboard_libnative_KBoardLlmNative_nativeGetLastEvalStats(JNIEnv * env, jclass, jlong) {
    jint zeros[3] = {0, 0, 0};
    jintArray out = env->NewIntArray(3);
    env->SetIntArrayRegion(out, 0, 3, zeros);
    return out;
}

} // extern "C"
