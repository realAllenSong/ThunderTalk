/* Sits between PortAudio and AudioToolbox (tools/patch_portaudio.py links it in at build time).

   PortAudio up to October 2026 watches kAudioOutputUnitProperty_IsRunning. CoreAudio calls that
   listener on its IO thread with the device's lock held, and the listener asks the audio unit for a
   property, which needs the unit's lock. Stopping a stream takes the same two locks the other way
   round, so now and then a stop never returned: the microphone stayed on and no later recording
   could start until the app was quit (PortAudio issue 1174, seen here on 2026-12-27).

   The listener only serves PortAudio's "stream finished" callback, which ThunderTalk does not use
   (tests/test_portaudio_patch.py keeps it that way). So it is never registered. Everything else
   goes straight to AudioToolbox.

   TT_SLOW_LISTENER is for the test: it registers the listener but holds it for 0.2 s, which turns
   the rare deadlock into one that happens every time. */
#include <AudioToolbox/AudioToolbox.h>
#include <dlfcn.h>
#include <unistd.h>

typedef OSStatus (*AddListener)(AudioUnit, AudioUnitPropertyID, AudioUnitPropertyListenerProc, void *);

#ifdef TT_SLOW_LISTENER
static AudioUnitPropertyListenerProc real_listener;
static void slow_listener(void *ref, AudioUnit unit, AudioUnitPropertyID prop, AudioUnitScope scope, AudioUnitElement el) {
    usleep(200000);
    real_listener(ref, unit, prop, scope, el);
}
#endif

OSStatus tt_add_listener(AudioUnit, AudioUnitPropertyID, AudioUnitPropertyListenerProc, void *) __asm("_AudioUnitAddPropertyListener");

OSStatus tt_add_listener(AudioUnit unit, AudioUnitPropertyID prop, AudioUnitPropertyListenerProc proc, void *ref) {
    if (prop == kAudioOutputUnitProperty_IsRunning) {
#ifdef TT_SLOW_LISTENER
        real_listener = proc;
        proc = slow_listener;
#else
        return noErr;
#endif
    }
    void *toolbox = dlopen("/System/Library/Frameworks/AudioToolbox.framework/AudioToolbox", RTLD_LAZY);
    AddListener next = toolbox ? (AddListener)dlsym(toolbox, "AudioUnitAddPropertyListener") : 0;
    return next ? next(unit, prop, proc, ref) : kAudioUnitErr_FailedInitialization;
}
