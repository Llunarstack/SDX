// Windows-native environment probe for toolkit.env_health.
using System.Runtime.InteropServices;
using System.Text.Json;

var report = new Dictionary<string, object?>
{
    ["os"] = RuntimeInformation.OSDescription,
    ["arch"] = RuntimeInformation.OSArchitecture.ToString(),
    ["framework"] = RuntimeInformation.FrameworkDescription,
    ["processors"] = Environment.ProcessorCount,
    ["machine"] = Environment.MachineName,
};
Console.WriteLine(JsonSerializer.Serialize(report));
