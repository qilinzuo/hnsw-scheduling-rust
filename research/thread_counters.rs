//! Read the current thread's counters already configured by mperf.
//! This module never configures global PMU state or enables additional events.
#[cfg(target_os = "macos")]
mod platform {
    use std::ffi::{c_char, c_int, c_void};

    unsafe extern "C" {
        fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    struct Library(*mut c_void);
    impl Drop for Library {
        fn drop(&mut self) {
            // SAFETY: this handle was returned by dlopen and is closed once.
            unsafe { dlclose(self.0) };
        }
    }

    pub struct Reader {
        _library: Library,
        read: unsafe extern "C" fn(u32, u32, *mut u64) -> c_int,
        pub count: usize,
    }

    impl Reader {
        pub fn open() -> Result<Self, Box<dyn std::error::Error>> {
            // SAFETY: static NUL-terminated path, RTLD_NOW, no owned pointer passed.
            let library = Library(unsafe {
                dlopen(
                    c"/System/Library/PrivateFrameworks/kperf.framework/kperf".as_ptr(),
                    2,
                )
            });
            if library.0.is_null() {
                return Err("cannot load kperf".into());
            }
            // SAFETY: valid library handle and static symbol names. All pointers
            // are checked before conversion to their kpc C API signatures.
            let pointers = unsafe {
                [
                    dlsym(library.0, c"kpc_get_thread_counting".as_ptr()),
                    dlsym(library.0, c"kpc_get_counter_count".as_ptr()),
                    dlsym(library.0, c"kpc_get_thread_counters".as_ptr()),
                ]
            };
            if pointers.iter().any(|p| p.is_null()) {
                return Err("required kpc reader symbols unavailable".into());
            }
            // SAFETY: signatures match the kpc API used by the pinned mperf.
            let (classes, count, read) = unsafe {
                let classes =
                    std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> u32>(pointers[0]);
                let count = std::mem::transmute::<*mut c_void, unsafe extern "C" fn(u32) -> u32>(
                    pointers[1],
                );
                let read = std::mem::transmute::<
                    *mut c_void,
                    unsafe extern "C" fn(u32, u32, *mut u64) -> c_int,
                >(pointers[2]);
                let classes = classes();
                (classes, count(classes) as usize, read)
            };
            if classes == 0 || count == 0 || count > 32 {
                return Err("thread counters inactive; launch through mperf".into());
            }
            Ok(Self {
                _library: library,
                read,
                count,
            })
        }

        pub fn snapshot(&self) -> Result<[u64; 32], Box<dyn std::error::Error>> {
            let mut values = [0; 32];
            // SAFETY: tid=0 means the current thread; values has the requested
            // 32 slots and the owning library outlives this function pointer.
            if unsafe { (self.read)(0, 32, values.as_mut_ptr()) } != 0 {
                return Err("cannot read current-thread counters".into());
            }
            Ok(values)
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod platform {
    pub struct Reader {
        pub count: usize,
    }
    impl Reader {
        pub fn open() -> Result<Self, Box<dyn std::error::Error>> {
            Err("PMU reader requires macOS".into())
        }
        pub fn snapshot(&self) -> Result<[u64; 32], Box<dyn std::error::Error>> {
            Err("PMU reader requires macOS".into())
        }
    }
}
pub use platform::Reader;
