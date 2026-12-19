// LiMu Helios 2.1 Windows installer.
// This console program is compiled by build_installer.py with the C# compiler
// that ships with Windows. It contains the project files as an embedded zip
// resource and installs everything needed to run LiMu Helios 2.1.

using System;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Text;

internal static class Program
{
    private const string AppName = "LiMu Helios 2.1";
    private const string PayloadResource = "payload.zip";

    private static int Main(string[] args)
    {
        string targetDir = null;
        bool skipModel = false;
        bool noPause = false;
        bool noShortcuts = false;

        for (int i = 0; i < args.Length; i++)
        {
            string arg = args[i];
            if (arg == "--dir" && i + 1 < args.Length)
            {
                targetDir = args[++i];
            }
            else if (arg.StartsWith("--dir="))
            {
                targetDir = arg.Substring("--dir=".Length);
            }
            else if (arg == "--skip-model")
            {
                skipModel = true;
            }
            else if (arg == "--no-pause")
            {
                noPause = true;
            }
            else if (arg == "--no-shortcuts")
            {
                noShortcuts = true;
            }
            else if (arg == "--help" || arg == "-h" || arg == "/?")
            {
                PrintUsage();
                return 0;
            }
            else
            {
                Console.Error.WriteLine("Unknown option: " + arg);
                PrintUsage();
                return 2;
            }
        }

        try
        {
            Console.OutputEncoding = Encoding.UTF8;
        }
        catch (Exception)
        {
            // Keep the default encoding when the console does not allow changes.
        }

        Console.WriteLine("====================================================");
        Console.WriteLine(" " + AppName + " - Installer");
        Console.WriteLine("====================================================");
        Console.WriteLine();
        Console.WriteLine("This installer prepares everything needed to run " + AppName + ":");
        Console.WriteLine("  - Python virtual environment and dependencies");
        Console.WriteLine("  - llama.cpp runtime (CPU, plus CUDA for NVIDIA GPUs)");
        Console.WriteLine("  - Default GGUF language model, downloaded and verified");
        Console.WriteLine("  - Local embedding model and databases");
        Console.WriteLine("  - Desktop and Start Menu shortcuts");
        Console.WriteLine();

        if (string.IsNullOrEmpty(targetDir))
        {
            targetDir = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
                "LiMu-Helios-2.1");
        }
        targetDir = Path.GetFullPath(targetDir);
        Console.WriteLine("Install folder: " + targetDir);
        if (Directory.Exists(targetDir) && File.Exists(Path.Combine(targetDir, "main.py")))
        {
            Console.WriteLine("An existing installation was found. Project files will be updated.");
            Console.WriteLine("Your models, runtime, knowledge database and conversations are kept.");
        }
        Console.WriteLine();

        int result = 0;
        try
        {
            Directory.CreateDirectory(targetDir);

            Console.WriteLine("[1/5] Extracting application files ...");
            result = ExtractPayload(targetDir);
            if (result != 0)
            {
                Pause(noPause);
                return result;
            }

            string installBat = Path.Combine(targetDir, "install.bat");
            if (!File.Exists(installBat))
            {
                Console.Error.WriteLine("ERROR: install.bat was not found after extraction: " + installBat);
                Pause(noPause);
                return 1;
            }

            Console.WriteLine();
            Console.WriteLine("[2/5] Installing the Python environment, dependencies and llama.cpp runtime ...");
            Console.WriteLine("This is the longest step (several minutes). Progress is shown below.");
            Console.WriteLine();
            result = Run("cmd.exe", "/c \"\"" + installBat + "\"\"", targetDir);
            if (result != 0)
            {
                Console.Error.WriteLine("ERROR: install.bat failed with exit code " + result + ".");
                Console.Error.WriteLine("Read the messages above, fix the problem, then run this installer again.");
                Pause(noPause);
                return result;
            }

            string venvPython = Path.Combine(targetDir, ".venv", "Scripts", "python.exe");
            if (!File.Exists(venvPython))
            {
                Console.Error.WriteLine("ERROR: The virtual environment was not created: " + venvPython);
                Pause(noPause);
                return 1;
            }

            Console.WriteLine();
            if (skipModel)
            {
                Console.WriteLine("[3/5] Model download skipped (--skip-model).");
            }
            else
            {
                Console.WriteLine("[3/5] Downloading and verifying the default language model (about 1.1 GB).");
                Console.WriteLine("Internet access is needed for this step. The file is checked after download.");
                Console.WriteLine();
                result = Run(venvPython, "scripts\\download_model.py", targetDir);
                if (result != 0)
                {
                    Console.Error.WriteLine("ERROR: The model download failed with exit code " + result + ".");
                    Console.Error.WriteLine("Check your internet connection, then run this installer again.");
                    Console.Error.WriteLine("The download resumes from a partial file when possible.");
                    Pause(noPause);
                    return result;
                }
            }

            Console.WriteLine();
            Console.WriteLine("[4/5] Verifying the installation and preparing the local embedding model ...");
            Console.WriteLine();
            // The model file was checked by download_model.py (size and SHA-256).
            // Verification here checks Python, dependencies, runtime, databases and embeddings.
            string verifyArgs = "scripts\\verify_installation.py --check-embeddings --skip-model";
            result = Run(venvPython, verifyArgs, targetDir);
            if (result != 0)
            {
                Console.Error.WriteLine("ERROR: Installation verification failed with exit code " + result + ".");
                Console.Error.WriteLine("Read the [FAIL] lines above, fix the problem, then run this installer again.");
                Pause(noPause);
                return result;
            }

            Console.WriteLine();
            Console.WriteLine("[5/5] Creating shortcuts ...");
            if (noShortcuts)
            {
                Console.WriteLine("Shortcuts skipped (--no-shortcuts).");
            }
            else
            {
                CreateShortcuts(targetDir);
            }

            Console.WriteLine();
            Console.WriteLine("====================================================");
            Console.WriteLine(" " + AppName + " is installed.");
            Console.WriteLine("====================================================");
            Console.WriteLine();
            Console.WriteLine("Start it with:");
            Console.WriteLine("  - The \"" + AppName + "\" shortcut on the Desktop or Start Menu");
            Console.WriteLine("  - Or: " + Path.Combine(targetDir, "run.bat"));
            Console.WriteLine();
            Console.WriteLine("The first start shows a menu. Choose Chat or Code, and pick the Low,");
            Console.WriteLine("Efficient or Max profile for your computer.");
            Console.WriteLine();
            Console.WriteLine("To remove it later: run uninstall.bat in " + targetDir);
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine("ERROR: Installation failed: " + ex.Message);
            result = 1;
        }

        Pause(noPause);
        return result;
    }

    private static void PrintUsage()
    {
        Console.WriteLine("Usage: " + AppName + " Setup [options]");
        Console.WriteLine();
        Console.WriteLine("Installs " + AppName + " for the current user.");
        Console.WriteLine();
        Console.WriteLine("Options:");
        Console.WriteLine("  --dir <folder>     Install into this folder (default: %LOCALAPPDATA%\\LiMu-Helios-2.1)");
        Console.WriteLine("  --skip-model       Do not download the language model");
        Console.WriteLine("  --no-shortcuts     Do not create Desktop and Start Menu shortcuts");
        Console.WriteLine("  --no-pause         Do not wait for Enter at the end");
        Console.WriteLine("  --help             Show this help");
    }

    private static int ExtractPayload(string targetDir)
    {
        Assembly assembly = Assembly.GetExecutingAssembly();
        using (Stream stream = assembly.GetManifestResourceStream(PayloadResource))
        {
            if (stream == null)
            {
                Console.Error.WriteLine("ERROR: The installer payload is missing.");
                return 1;
            }
            string root = Path.GetFullPath(targetDir).TrimEnd(Path.DirectorySeparatorChar) + Path.DirectorySeparatorChar;
            int count = 0;
            using (ZipArchive archive = new ZipArchive(stream, ZipArchiveMode.Read))
            {
                foreach (ZipArchiveEntry entry in archive.Entries)
                {
                    if (entry.FullName.EndsWith("/") || entry.FullName.EndsWith("\\"))
                    {
                        continue;
                    }
                    string relative = entry.FullName.Replace('/', Path.DirectorySeparatorChar);
                    string destination = Path.GetFullPath(Path.Combine(targetDir, relative));
                    if (!destination.StartsWith(root, StringComparison.OrdinalIgnoreCase))
                    {
                        Console.Error.WriteLine("ERROR: Unsafe path in installer payload: " + entry.FullName);
                        return 1;
                    }
                    string parent = Path.GetDirectoryName(destination);
                    if (!string.IsNullOrEmpty(parent))
                    {
                        Directory.CreateDirectory(parent);
                    }
                    entry.ExtractToFile(destination, true);
                    count++;
                }
            }
            Console.WriteLine("Extracted " + count + " files.");
            return 0;
        }
    }

    private static int Run(string fileName, string arguments, string workingDirectory)
    {
        ProcessStartInfo info = new ProcessStartInfo(fileName, arguments);
        info.UseShellExecute = false;
        info.WorkingDirectory = workingDirectory;
        try
        {
            using (Process process = Process.Start(info))
            {
                if (process == null)
                {
                    Console.Error.WriteLine("ERROR: Could not start " + fileName);
                    return 1;
                }
                process.WaitForExit();
                return process.ExitCode;
            }
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine("ERROR: Could not start " + fileName + ": " + ex.Message);
            return 1;
        }
    }

    private static void CreateShortcuts(string targetDir)
    {
        try
        {
            string runBat = Path.Combine(targetDir, "run.bat");
            Type shellType = Type.GetTypeFromProgID("WScript.Shell");
            if (shellType == null)
            {
                Console.WriteLine("Note: shortcut support is not available on this system.");
                return;
            }
            dynamic shell = Activator.CreateInstance(shellType);
            string desktop = Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
            if (!string.IsNullOrEmpty(desktop))
            {
                CreateShortcut(shell, Path.Combine(desktop, AppName + ".lnk"), runBat, targetDir);
            }
            string startMenu = Environment.GetFolderPath(Environment.SpecialFolder.Programs);
            if (!string.IsNullOrEmpty(startMenu))
            {
                string folder = Path.Combine(startMenu, AppName);
                Directory.CreateDirectory(folder);
                CreateShortcut(shell, Path.Combine(folder, AppName + ".lnk"), runBat, targetDir);
            }
            Console.WriteLine("Desktop and Start Menu shortcuts created: " + AppName);
        }
        catch (Exception ex)
        {
            Console.WriteLine("Note: shortcuts were not created: " + ex.Message);
        }
    }

    private static void CreateShortcut(dynamic shell, string linkPath, string targetPath, string workingDirectory)
    {
        dynamic shortcut = shell.CreateShortcut(linkPath);
        shortcut.TargetPath = targetPath;
        shortcut.WorkingDirectory = workingDirectory;
        shortcut.Description = "Start " + AppName;
        shortcut.Save();
    }

    private static void Pause(bool noPause)
    {
        if (noPause)
        {
            return;
        }
        try
        {
            if (!Console.IsInputRedirected)
            {
                Console.WriteLine();
                Console.Write("Press Enter to close this window ...");
                Console.ReadLine();
            }
        }
        catch (Exception)
        {
            // Ignore console input problems during shutdown.
        }
    }
}
