# Configuring the builtin MQT Core QDMI driver

The builtin MQT Core QDMI driver reads device definitions from JSON files called
manifests. Each definition associates a stable device ID with a native library
and session settings. Several IDs can refer to the same library with different
settings.

If you [install a provider package](index.md#connect-to-a-provider), MQT Core
discovers its manifests automatically in Python. You can list the registered IDs
without loading libraries or contacting providers. `builtin_driver.open_device`
loads only the device you select.

Other QDMI drivers can use their own configuration formats. The C++ and Python
`Session` APIs work with any compatible QDMI client library.

:::{warning}
QDMI configuration is a native-code loading trust boundary. Use configuration
files and device libraries only from trusted sources. Project discovery starts
at the current working directory and searches its parent directories. Before you
process an untrusted checkout, set `MQT_CORE_QDMI_CONFIG_FILE` to an
administrator-controlled file or use a working directory outside that checkout.
The explicit file replaces system, user, and project discovery but retains
packaged device definitions. Treat `MQT_CORE_QDMI_CONFIG_JSON` as trusted input
too.
:::

Decimal numbers in JSON configuration require the C numeric locale
(`LC_NUMERIC=C`).

## Provider credentials

Configure access before opening a remote device. You can use the installed
device definitions without putting credentials in `qdmi.json`.

- **Amazon Braket** uses the
  [AWS SDK credential chain](https://amazon-braket-qdmi-device.readthedocs.io/latest/configuration.html).
  Set `AWS_PROFILE` to select a profile. Jobs on SV1 and on QPUs also need
  access to an S3 result bucket.
- **IBM Quantum** reads your IBM Cloud API key from `IBM_QUANTUM_API_KEY` and
  your instance's cloud resource name from `IBM_QUANTUM_INSTANCE_CRN`. See
  [IBM session configuration](https://ibm-qdmi-device.readthedocs.io/latest/configuration.html#session-configuration)
  for other ways to supply the key.
- **IQM Resonance** reads `IQM_TOKEN` or `IQM_TOKENS_FILE`. The same
  [authentication methods](https://iqm-finland.github.io/QDMI-on-IQM/configuration.html#authentication-methods)
  apply to mock devices such as `iqm.emerald.mock`.
- **Pasqal** reads `PASQAL_EMAIL`, `PASQAL_PASSWORD`, and `PASQAL_PROJECT_ID`.
  Set the project ID to the UUID of a project you can access. The device accepts
  only Pulser sequences. See
  [Pasqal authentication](https://pasqal-qdmi-device.readthedocs.io/latest/authentication.html)
  and the
  [Pasqal usage guide](https://pasqal-qdmi-device.readthedocs.io/latest/usage.html)
  for an example on `pasqal.emu-free`.

## Device definitions

To register a device yourself, create a `qdmi.json` file like this one.

```json
{
  "schema-version": 1,
  "qdmi": {
    "devices": [
      {
        "id": "example.device",
        "library": "libexample-device.so",
        "prefix": "EXAMPLE",
        "enabled": true,
        "session": {
          "base-url": "https://device.example",
          "auth-file": "credentials.json",
          "device-config": {
            "file": "device.json"
          }
        }
      }
    ]
  }
}
```

The driver returns the configured `id` through `QDMI_DEVICE_PROPERTY_ID`,
overriding any device-reported default. Child-device IDs remain optional; the
driver forwards a reported ID or `QDMI_ERROR_NOTSUPPORTED` without generating
child IDs.

Every enabled definition requires a stable, unique `id`, a `library`, and a QDMI
symbol `prefix`. The `session` object supports `base-url`, `token`, `auth-file`,
`auth-url`, `username`, `password`, `project-id`, `backend`,
`request-timeout-ms`, `device-config`, and `custom1` through `custom5`. Custom
session parameters are strings; the device interprets their contents.

Set `project-id` to the provider project for this device, or pass `project_id`
to `builtin_driver.open_device` in Python. Each device can use its own project.
The builtin driver forwards the ID only to the configured device. Other drivers
may map a client session project to a provider project according to their own
accounting policy.

The stable `id` selects a device registration. Set `backend` in its `session` to
choose a backend offered by that provider. For example, if the provider accepts
`simulator`, call
`builtin_driver.open_device("example.device", backend="simulator")` to override
the manifest default for one session. The device must accept the requested
backend or the session fails to open.

Some providers also accept a legacy setting such as `base-url` or `custom1` to
select a backend. The driver sends the manifest `backend` before legacy settings
and a per-call `backend` after them. Remove obsolete settings when you switch to
`backend` because the provider can reject any value it receives.

Set `request-timeout-ms` to a positive integer to limit how long each request to
a provider can take. For example, `"request-timeout-ms": 30000` allows 30
seconds per request. Omit it to use the device default. In Python, pass
`request_timeout_ms` to `builtin_driver.open_device` or include it in the
session parameters for your SDK.

See [Set session parameters](driver.md#set-session-parameters) for examples
using Qiskit, PennyLane, and CUDA-Q.

`device-config` selects exactly one device configuration source:

```json
{"device-config": {"inline": {"schema-version": 1}}}
```

or:

```json
{"device-config": {"file": "device.json"}}
```

The inline value must be a JSON object. A relative file path is resolved against
the registry file that declares it. The complete source is one merge field:
changing from `inline` to `file` at a higher-precedence layer replaces the
inherited inline JSON. The MQT Core driver adapts inline JSON to QDMI v1 CUSTOM1
and a file path to CUSTOM2 when opening the native session. Consequently,
`device-config` cannot be combined with raw `custom1` or `custom2`; CUSTOM3
through CUSTOM5 remain available to device implementations.

Relative library and authentication-file paths are resolved against the file
that declared them. For `MQT_CORE_QDMI_CONFIG_JSON`, they resolve against the
current working directory.

Unknown keys, invalid types, duplicate IDs within one source, unsupported schema
versions, and incomplete enabled definitions are hard errors. Diagnostics name
the source and configuration path. Credentials and session values are not
included in Driver warnings.

## Discovery and precedence

Definitions are merged field by field by ID, from lowest to highest precedence:

1. generated `*.qdmi.json` fragments packaged beside the MQT Core Driver and
   trusted manifests staged by installed packages, followed by fragments from
   `MQT_CORE_QDMI_MANIFEST_DIRS`;
2. the system `qdmi.json`;
3. the user or XDG `qdmi.json`;
4. the nearest project `qdmi.json`;
5. `MQT_CORE_QDMI_CONFIG_JSON`.

On Unix, file configuration uses `/etc/mqt-core/qdmi.json` and then
`${XDG_CONFIG_HOME}/mqt-core/qdmi.json`, falling back to
`${HOME}/.config/mqt-core/qdmi.json`. On Windows, it uses the corresponding
`mqt-core/qdmi.json` files below `PROGRAMDATA` and `APPDATA`.

An entry containing only its ID and `"enabled": false` masks an inherited
definition. Since definitions are merged field by field, a later definition with
the same ID must explicitly set `"enabled": true` to enable it again. The driver
omits disabled devices from the catalogue and reports
`QDMI_ERROR_PERMISSIONDENIED` when you try to open one by ID.

`MQT_CORE_QDMI_CONFIG_FILE` replaces the system, user, and project levels while
retaining installed manifests.

## Installed device manifests

If a device ID is missing, check which packages advertise QDMI manifests in your
Python environment. You can do this before configuring the driver.

```python
from mqt.core.qdmi_discovery import installed_manifests

for package, path in installed_manifests():
    print(package, path)
```

{py:func}`~mqt.core.qdmi_discovery.installed_manifests` reads package metadata
without importing providers or opening the files. To see which devices the
driver enables after applying
[configuration overrides](#discovery-and-precedence), use
[`registered_device_ids()`](#using-configured-devices).

Set `MQT_CORE_QDMI_MANIFEST_DIRS` before using the driver to discover manifests
in directories supplied by independently installed providers. Separate the
directories with `:` on Unix or `;` on Windows. The driver reads `*.qdmi.json`
files in each directory in filename order, following the directory list from
left to right. It skips empty entries and missing directories. Use trusted
directories and keep each manifest with its device library so relative library
paths resolve.

If a provider offers a `--catalog_path` command, use the directory containing
the manifest it returns. On Unix, a search list looks like this.

```bash
export MQT_CORE_QDMI_MANIFEST_DIRS="/path/to/provider-a/lib:/path/to/provider-b/lib"
```

Native applications that already know the file path can call
`MQT_CORE_QDMI_driver_add_manifest_v1` before listing or opening devices. The
Runtime SDK declares this function, stable ID enumeration, and targeted session
allocation in `qdmi/driver/DriverExtension.h`. See the native {doc}`../cpp_api`
example for session setup.

Python distributions advertise the module containing their device manifests:

```toml
[project.entry-points]
"mqt.core.qdmi.manifests".vendor = "vendor.qdmi"
```

The entry-point name identifies the device implementation. Its value is a module
path. MQT Core reads the distribution's installed file list and registers the
`*.qdmi.json` files below that module without importing it or loading device
libraries. The Python API and `mqt-core run` and `simulate` discover installed
manifests. The `compile` command skips discovery unless you pass a QDMI option
or an LLVM response file (`@file`). During discovery, an invalid manifest
produces a warning and the remaining manifests are still processed, including
those from the same package. Installed manifests form the lowest-precedence
configuration layer.

Applications can register a manifest explicitly when a missing or invalid file
must stop startup:

```python
from mqt.core.qdmi import builtin_driver

builtin_driver.add_manifest("vendor/device/example.qdmi.json")
```

Register manifests before listing or opening devices with the MQT Core QDMI
driver. The driver keeps the definitions it validated when you first registered
each file. Registering the same path again has no effect, even if the file
changed. Explicit registration rejects conflicting IDs in distinct files.
Configuration becomes immutable when the driver first reads the catalogue,
either for enumeration or for opening a device.

`builtin_driver` always uses the builtin MQT Core QDMI driver, independently of
`MQT_CORE_QDMI_DRIVER`. Standard `Session` calls honor that environment
variable.

## Using configured devices

List enabled stable IDs without loading device libraries or contacting devices:

```python
from mqt.core.qdmi import builtin_driver

print(builtin_driver.registered_device_ids())
```

The list includes configured devices that are unavailable or need credentials.
Use `builtin_driver.open_device(device_id, ...)` to open only the selected
device. MQT Core supplies `mqt.ddsim.default` for local execution. Other
configured IDs may refer to simulator or compilation-only devices, including the
models described in {doc}`sc_device`.

With the MQT Core driver, standard `Session` enumeration initializes configured
devices and skips those that fail to open. Another driver may present a
different device list and configuration behavior.

Set `MQT_CORE_QDMI_CONFIG_FILE` or `MQT_CORE_QDMI_CONFIG_JSON` before the first
driver call. Use `Session().get_device(device_id)` to select a device in a fresh
driver session. The returned {py:class}`~mqt.core.qdmi.Device` and any
{py:class}`~mqt.core.qdmi.Device.Site`,
{py:class}`~mqt.core.qdmi.Device.Operation`, or {py:class}`~mqt.core.qdmi.Job`
wrapper derived from it keeps that driver session alive. The session is released
after the last such wrapper is destroyed.

In C++, use {cpp-api:func}`qdmi::Session::create` to start a driver session.
Call {cpp-api:func}`qdmi::Session::getDevices` to enumerate its devices or
{cpp-api:func}`qdmi::Session::getDevice` to select one by ID. To open just one
configured device through the builtin driver, use
{cpp-api:func}`qdmi::builtin_driver::openDevice`.

Multiple definitions may refer to the same library and prefix. MQT Core reuses
the initialized library while creating a fresh QDMI device session, with its own
session parameters, for every definition.

## Native applications

The Python wheel supplies a runtime CMake package for the builtin driver, QDMI
devices, and tools. Use `MQT::CoreQDMIDriver` to link the QDMI C client
interface; see {doc}`../cpp_api` for a complete example.

The C++ QDMI wrapper requires a source installation. Request its `Development`
component and copy the driver and selected devices beside your application:

```cmake
find_package(mqt-core CONFIG REQUIRED COMPONENTS Development)
add_executable(my-application main.cpp)
target_link_libraries(my-application PRIVATE MQT::CoreQDMI)
mqt_copy_qdmi_runtime(my-application MQT::CoreQDMIScDevice MQT::CoreQDMI_DDSIM_Device)
```

The helper copies each library and its declared bundle files, including
manifests, configuration files, and the DDSIM worker. Builtin devices statically
link their implementation dependencies. Keep each bundle together when moving
it; supported platform runtimes are still required. The application uses its
build RPATH during the build.

Manifests contain library filenames relative to their own directory. Keep each
manifest beside its device library when moving an installation. The MQT Core
QDMI driver discovers manifests beside itself; an explicit
`MQT_CORE_QDMI_CONFIG_FILE` can instead select devices installed elsewhere.

Inside a MQT Core build, omitting the device list copies all devices registered
through `mqt_configure_qdmi_device`. An installed consumer selects the exported
targets it needs, as above.

An external device implementation needs no MQT Core build dependency. QDMI's
CMake helper exports the stable ID and symbol prefix as target metadata:

```cmake
configure_qdmi_device_target(TARGET example-device ID example.device PREFIX EXAMPLE)
```

For such a target, `mqt_copy_qdmi_runtime` generates the manifest. Targets with
an existing manifest can export `QDMI_MANIFEST_NAME` instead. Additional files
listed in `QDMI_RUNTIME_FILES` are copied from the device library's directory.
Providers must declare any companion files their device needs; the helper does
not discover transitive shared-library dependencies.
