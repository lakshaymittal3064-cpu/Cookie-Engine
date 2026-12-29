"""Cookie Manager graphical application."""

import argparse
import os
import subprocess
import sys
import queue
import threading
import tkinter as tk

from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from cookie_version import VERSION_TAG, RELEASE_CHANNEL
from cookie_engine_info import identify_engine
from cookie_updater import check_for_updates, UpdateError
from cookie_reminders import reminder_active, postpone_update
from cookie_settings import load_settings, save_settings, DEFAULT_SETTINGS


BG = "#111827"
PANEL = "#1F2937"
PRIMARY = "#2563EB"
TEXT = "#F9FAFB"
MUTED = "#9CA3AF"
GREEN = "#4ADE80"
RED = "#F87171"


def apply_theme(theme):
    global BG, PANEL, PRIMARY, TEXT, MUTED, GREEN, RED

    if theme == "system":
        theme = "dark"

        if sys.platform == "win32":
            try:
                import winreg

                with winreg.OpenKey(
                    winreg.HKEY_CURRENT_USER,
                    r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"
                ) as key:
                    value, _ = winreg.QueryValueEx(
                        key, "AppsUseLightTheme"
                    )

                theme = "light" if value else "dark"

            except OSError:
                pass

        elif sys.platform == "darwin":
            try:
                result = subprocess.run(
                    ["defaults", "read", "-g", "AppleInterfaceStyle"],
                    capture_output=True,
                    text=True,
                    timeout=2
                )

                theme = (
                    "dark" if result.stdout.strip() == "Dark"
                    else "light"
                )

            except (OSError, subprocess.TimeoutExpired):
                pass

    if theme == "light":
        BG = "#F3F4F6"
        PANEL = "#FFFFFF"
        PRIMARY = "#BFDBFE"
        TEXT = "#111827"
        MUTED = "#4B5563"
        GREEN = "#15803D"
        RED = "#B91C1C"

    else:
        BG = "#111827"
        PANEL = "#1F2937"
        PRIMARY = "#2563EB"
        TEXT = "#F9FAFB"
        MUTED = "#9CA3AF"
        GREEN = "#4ADE80"
        RED = "#F87171"


class CookieManager:

    def __init__(self, root, engine_path, settings):
        self.root = root
        self.settings = settings
        self.engine_path = Path(engine_path)
        self.installed_version = None
        self.detection_id = 0
        self.results = queue.Queue()
        self.update_results = queue.Queue()
        self.update_busy = False
        self.download_job = None
        self.download_dialog = None
        self.installation_context = None
        self.auto_download_context = None
        self.auto_verified = None

        from cookie_update_cache import VerifiedUpdateCache

        self.update_cache = VerifiedUpdateCache()

        self.available_update = None
        self.startup_check_attempted = False

        root.title("Cookie Manager")
        root.geometry("620x650")
        root.minsize(540, 620)
        root.configure(bg=BG)

        self.container = tk.Frame(root, bg=BG)
        self.container.pack(
            fill="both", expand=True, padx=28, pady=18
        )

        self.build_interface()
        self.refresh_status()
        self.root.after(100, self.poll_results)
        self.root.after(100, self.poll_update_results)

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.request_manager_close
        )

    def label(self, parent, text, size=11,
              color=TEXT, bold=False, bg=BG):

        return tk.Label(
            parent,
            text=text,
            font=("Segoe UI", size, "bold" if bold else "normal"),
            fg=color,
            bg=bg,
            anchor="w"
        )

    def button(self, text, command=None,
               color=PANEL, enabled=True):

        widget = tk.Button(
            self.container,
            text=text,
            command=command,
            font=("Segoe UI", 11, "bold"),
            bg=color,
            fg=TEXT,
            activebackground=PRIMARY,
            activeforeground=TEXT,
            disabledforeground=MUTED,
            relief="flat",
            borderwidth=0,
            pady=7,
            state="normal" if enabled else "disabled"
        )

        widget.pack(fill="x", pady=4)
        return widget

    def build_interface(self):

        self.label(
            self.container, "Cookie Manager", 26, bold=True
        ).pack(fill="x")

        self.label(
            self.container,
            "Open-source chess intelligence",
            color=MUTED
        ).pack(fill="x", pady=(0, 20))

        panel = tk.Frame(self.container, bg=PANEL)
        panel.pack(fill="x", pady=(0, 15))

        self.label(
            panel, "MANAGER VERSION", 10,
            color=MUTED, bg=PANEL
        ).pack(fill="x", padx=16, pady=(14, 0))

        self.label(
            panel, VERSION_TAG, 24,
            bold=True, bg=PANEL
        ).pack(fill="x", padx=16)

        self.status = self.label(
            panel, "", 11, bg=PANEL
        )
        self.status.pack(fill="x", padx=16, pady=4)

        self.channel_label = self.label(
            panel,
            f"Preferred channel: {self.settings['release_channel'].title()}",
            color=MUTED, bg=PANEL
        )
        self.channel_label.pack(fill="x", padx=16)

        self.path_label = self.label(
            panel, "", 9, color=MUTED, bg=PANEL
        )
        self.path_label.configure(
            wraplength=460, justify="left"
        )
        self.path_label.pack(
            fill="x", padx=16, pady=(4, 14)
        )

        self.update_button = self.button(
            "Check for Updates",
            self.start_update_check,
            color=PRIMARY,
            enabled=False
        )

        self.button(
            "Select Engine",
            self.select_engine
        )

        self.open_button = self.button(
            "Open Engine Folder",
            self.open_engine_folder
        )

        self.button(
            "Settings",
            self.open_settings
        )

        self.button(
            "Exit Cookie Manager",
            self.request_manager_close
        )

        self.label(
            self.container,
            "COOKIE ENGINE | COMMUNITY POWERED",
            9,
            color=MUTED
        ).pack(pady=(15, 0))

    def refresh_status(self):

        self.detection_id += 1
        detection_id = self.detection_id
        self.installed_version = None
        self.available_update = None
        self.refresh_update_button()

        found = self.engine_path.is_file()

        self.path_label.configure(
            text=str(self.engine_path)
        )

        self.open_button.configure(
            state="normal" if found else "disabled"
        )

        if not found:
            self.status.configure(
                text="Engine file not found",
                fg=RED
            )
            return

        self.status.configure(
            text="Detecting engine version...",
            fg=MUTED
        )

        threading.Thread(
            target=self.detect_version,
            args=(self.engine_path, detection_id),
            daemon=True
        ).start()

    def detect_version(self, path, detection_id):

        try:
            version = identify_engine(path)
            self.results.put((detection_id, version, None))

        except Exception as exc:
            self.results.put((detection_id, None, str(exc)))

    def poll_results(self):

        while True:
            try:
                detection_id, version, error = self.results.get_nowait()
            except queue.Empty:
                break

            if detection_id != self.detection_id:
                continue

            if error is not None:
                self.installed_version = None

                self.status.configure(
                    text="Engine version could not be detected",
                    fg=RED
                )

            else:
                self.installed_version = version

                self.status.configure(
                    text=f"Installed engine: {version}",
                    fg=GREEN
                )

        self.refresh_update_button()
        self.maybe_startup_check()
        self.root.after(100, self.poll_results)

    def refresh_update_button(self):

        if (
            self.auto_download_context is not None
            and self.download_job is not None
        ):

            snapshot = self.download_job.snapshot()

            percent = (
                int(snapshot.downloaded * 100 / snapshot.total)
                if snapshot.total else 0
            )

            title = (
                "Cancelling automatic download..."
                if snapshot.cancellation_requested
                else f"Cancel Auto Download ({percent}%)"
            )

            self.update_button.configure(
                state=(
                    "disabled"
                    if snapshot.cancellation_requested
                    else "normal"
                ),
                text=title,
                bg=PRIMARY,
                fg=TEXT
            )

            return

        if self.available_update is not None:

            if (
                self.available_update["channel"]
                != self.settings["release_channel"]
                or self.available_update["installed"]
                != self.installed_version
            ):
                self.available_update = None

        enabled = (
            self.installed_version is not None
            and not self.update_busy
            and self.download_job is None
        )

        color = PRIMARY
        foreground = TEXT

        if self.download_job is not None:

            title = "Verifying Download..."

        elif self.update_busy:

            title = "Checking for Updates..."

        elif self.available_update is not None:

            title = (
                (
                    "Update Ready - "
                    if self.auto_verified == self.available_update
                    else "Update Available - "
                )
                + self.available_update["latest"]
            )

            color = "#166534"
            foreground = "#FFFFFF"

        else:

            title = "Check for Updates"

        self.update_button.configure(
            state="normal" if enabled else "disabled",
            text=title,
            bg=color,
            fg=foreground,
            activebackground=color,
            activeforeground=foreground
        )

    def automatic_checks_allowed(self):

        return (
            self.settings["auto_check_updates"]
            and self.settings["update_mode"] != "manual"
        )

    def maybe_startup_check(self):

        if self.startup_check_attempted:
            return

        if self.installed_version is None:
            return

        self.startup_check_attempted = True

        if self.automatic_checks_allowed():
            self.start_update_check(manual=False)

    def start_update_check(self, manual=True):

        if self.auto_download_context is not None:

            if manual and self.download_job is not None:

                self.download_job.cancel()

                self.refresh_update_button()

            return

        if (
            self.update_busy
            or self.download_job is not None
            or self.installed_version is None
        ):
            return

        self.refresh_update_button()

        if manual and self.available_update is not None:

            self.show_update_dialog(self.available_update)

            return

        if not manual and not self.automatic_checks_allowed():
            return

        self.update_busy = True
        self.available_update = None
        self.refresh_update_button()

        threading.Thread(
            target=self.update_worker,
            args=(
                self.installed_version,
                self.settings["release_channel"],
                self.detection_id,
                manual
            ),
            daemon=True
        ).start()

    def update_worker(self, installed, channel,
                      detection_id, manual):

        try:

            result = check_for_updates(installed, channel)
            error = None

        except UpdateError as exc:

            result = None
            error = str(exc)

        except Exception:

            result = None
            error = "Unexpected update checker error."

        self.update_results.put(
            (detection_id, channel, manual, result, error)
        )

    def start_automatic_download(self, result, show_popup):

        from cookie_update_cache import automatic_download_allowed

        from cookie_update_job import UpdateJob

        if (
            not automatic_download_allowed(self.settings)
            or self.download_job is not None
            or result.get("channel") != "stable"
        ):

            return False

        def work(progress, cancelled):

            return self.update_cache.prefetch_official(
                result["installed"],
                result["latest"],
                progress,
                cancelled
            )

        job = UpdateJob(work)

        try:

            job.start()

        except Exception:

            return False

        self.auto_verified = None
        self.download_job = job
        self.auto_download_context = (
            dict(result), show_popup
        )

        self.refresh_update_button()

        self.root.after(
            100, self.poll_automatic_download
        )

        return True

    def poll_automatic_download(self):

        from cookie_update_cache import automatic_download_allowed

        job = self.download_job

        if job is None or self.auto_download_context is None:
            return

        result, show_popup = self.auto_download_context

        current = (
            result == self.available_update
            and result["installed"] == self.installed_version
            and automatic_download_allowed(self.settings)
        )

        if not current:

            job.cancel()

        if not job.wait(0):

            self.refresh_update_button()

            self.root.after(
                100, self.poll_automatic_download
            )

            return

        snapshot = job.snapshot()

        self.download_job = None
        self.auto_download_context = None

        if snapshot.status == "success" and current:

            verified = job.result()

            if (
                isinstance(verified, dict)
                and verified.get("verified") is True
                and verified.get("version") == result["latest"]
            ):

                self.auto_verified = result

        self.refresh_update_button()

        from cookie_update_cache import automatic_install_allowed

        if (
            snapshot.status == "success"
            and automatic_install_allowed(
                self.settings,
                verified=self.auto_verified == result,
                current=current,
                launcher_ready=(
                    self.managed_launcher_path() is not None
                ),
                can_prompt=(
                    show_popup
                    and self.root.grab_current() is None
                    and not reminder_active(
                        self.settings, result["latest"]
                    )
                )
            )
        ):

            self.start_managed_installation(
                result, None
            )

            return

        if (
            current
            and show_popup
            and self.settings["show_update_popup"]
            and not reminder_active(
                self.settings, result["latest"]
            )
            and self.root.grab_current() is None
        ):

            if snapshot.status == "success":

                self.show_update_dialog(result)

            elif snapshot.status == "failed":

                messagebox.showwarning(
                    "Automatic Download",
                    snapshot.error,
                    parent=self.root
                )


    def poll_update_results(self):

        try:

            detection_id, channel, manual, result, error = (
                self.update_results.get_nowait()
            )

        except queue.Empty:

            pass

        else:

            self.update_busy = False

            current = (
                detection_id == self.detection_id
                and channel == self.settings["release_channel"]
                and (manual or self.automatic_checks_allowed())
            )

            if current:

                if error is not None:

                    if manual:

                        messagebox.showwarning(
                            "Update Check",
                            error + "\n\nYou can continue using Cookie.",
                            parent=self.root
                        )

                elif result["status"] == "update_available":

                    self.available_update = dict(
                        result, channel=channel
                    )

                    self.refresh_update_button()

                    show_popup = manual or (
                        self.settings["show_update_popup"]
                        and not reminder_active(
                            self.settings,
                            result["latest"]
                        )
                    )

                    if not manual:

                        if self.start_automatic_download(
                            self.available_update, show_popup
                        ):

                            show_popup = False

                    if (
                        show_popup
                        and self.root.grab_current() is None
                    ):
                        self.show_update_dialog(
                            self.available_update
                        )

                elif manual:

                    messagebox.showinfo(
                        "Cookie Manager",
                        "No newer compatible release is available.",
                        parent=self.root
                    )

            self.refresh_update_button()

        self.root.after(100, self.poll_update_results)

    managed_installation_enabled = False

    def managed_launcher_path(self):

        if not self.managed_installation_enabled:
            return None

        base = (
            Path(sys.executable).resolve().parent
            if getattr(sys, "frozen", False)
            else Path(__file__).resolve().parent
        )

        name = (
            "CookieLauncher.exe"
            if os.name == "nt"
            else "CookieLauncher"
        )

        launcher = base / name

        return launcher if launcher.is_file() else None

    def request_manager_close(self):

        if self.download_job is not None:

            self.download_job.cancel()

            if (
                self.download_dialog is not None
                and self.download_dialog.winfo_exists()
            ):

                self.download_dialog.lift()

            return

        self.update_cache.close()

        self.root.destroy()

    def start_managed_installation(self, result, window):

        from cookie_managed import install_official_update

        launcher = self.managed_launcher_path()

        if (
            launcher is None
            or self.download_job is not None
            or self.update_busy
            or self.available_update != result
            or result["installed"] != self.installed_version
            or result.get("channel") != "stable"
            or self.settings["release_channel"] != "stable"
        ):

            messagebox.showwarning(
                "Cookie Manager",
                "Installation is unavailable or update information changed.",
                parent=window if window is not None else self.root
            )

            return

        confirmed = messagebox.askyesno(
            "Confirm Cookie Installation",
            f"Install Cookie {result['latest']}?\n\n"
            "Your existing executable will remain unchanged.\n"
            "Cookie Manager will select the managed launcher "
            "after successful installation.",
            parent=window if window is not None else self.root
        )

        if not confirmed:
            return

        installed = result["installed"]
        version = result["latest"]

        def work(progress, cancelled):

            return install_official_update(
                installed,
                version,
                progress,
                cancelled,
                cache=self.update_cache
            )

        self.begin_download_job(
            work,
            window,
            installation=(launcher, version)
        )

    def start_verified_download(self, result, window):

        from cookie_update_dialog import show_progress_dialog

        from cookie_update_preview import verify_download

        if self.download_job is not None or self.update_busy:
            return

        if (
            self.available_update != result
            or result["installed"] != self.installed_version
            or result.get("channel") != "stable"
            or self.settings["release_channel"] != "stable"
        ):

            messagebox.showwarning(
                "Cookie Manager",
                "Update information changed. Check again.",
                parent=window
            )

            return

        installed = result["installed"]
        version = result["latest"]

        def work(progress, cancelled):

            return verify_download(
                installed,
                version,
                progress,
                cancelled,
                cache=self.update_cache
            )

        self.begin_download_job(work, window)

    def begin_download_job(
        self, work, window, installation=None
    ):

        from cookie_update_dialog import show_progress_dialog

        if self.download_job is not None:
            return

        if window is not None:
            window.destroy()

        try:

            dialog, job = show_progress_dialog(
                self.root, work
            )

        except Exception as exc:

            messagebox.showerror(
                "Cookie Manager",
                str(exc),
                parent=self.root
            )

            return

        self.download_job = job
        self.download_dialog = dialog
        self.installation_context = installation

        self.refresh_update_button()

        self.root.after(
            100, self.poll_verified_download
        )

    def poll_verified_download(self):

        job = self.download_job

        if job is None:
            return

        dialog_open = (
            self.download_dialog is not None
            and self.download_dialog.winfo_exists()
        )

        if not job.wait(0) or dialog_open:

            self.root.after(
                100, self.poll_verified_download
            )

            return

        installation = self.installation_context

        self.download_job = None
        self.download_dialog = None
        self.installation_context = None

        if (
            installation is not None
            and job.snapshot().status == "success"
        ):

            launcher, version = installation

            state = job.result()

            if (
                not isinstance(state, dict)
                or state.get("active") != version
            ):

                messagebox.showwarning(
                    "Cookie Manager",
                    "Unable to confirm the activated version.",
                    parent=self.root
                )

            else:

                updated = dict(
                    self.settings,
                    engine_path=str(launcher)
                )

                if self.persist_settings(updated):

                    self.engine_path = launcher
                    self.refresh_status()

                    messagebox.showinfo(
                        "Cookie Manager",
                        f"Cookie {version} installed successfully.\n\n"
                        "Use CookieLauncher in your chess applications.",
                        parent=self.root
                    )

                else:

                    messagebox.showwarning(
                        "Cookie Manager",
                        "Installation succeeded, but the engine "
                        "selection could not be saved. "
                        "Select CookieLauncher manually.",
                        parent=self.root
                    )

        self.refresh_update_button()


    def show_update_dialog(self, result):

        if self.root.grab_current() is not None:
            return

        window = tk.Toplevel(self.root)

        window.title("Cookie Manager - Update Available")
        window.configure(bg=BG)
        window.minsize(460, 420)
        window.resizable(False, False)
        window.transient(self.root)

        frame = tk.Frame(window, bg=BG)
        frame.pack(fill="both", expand=True, padx=24, pady=20)

        self.label(
            frame,
            "Update Available!",
            22,
            color=GREEN,
            bold=True
        ).pack(anchor="w", pady=(0, 10))

        self.label(
            frame,
            "A new version of Cookie is available.",
            11,
            color=MUTED
        ).pack(anchor="w", pady=(0, 15))

        panel = tk.Frame(frame, bg=PANEL)

        panel.pack(fill="x", pady=(0, 12))

        for name, value in (
            ("Installed version", result["installed"]),
            ("Latest version", result["latest"])
        ):

            row = tk.Frame(panel, bg=PANEL)

            row.pack(fill="x", padx=14, pady=8)

            self.label(
                row,
                name,
                bg=PANEL
            ).pack(side="left")

            self.label(
                row,
                value,
                color=GREEN,
                bold=True,
                bg=PANEL
            ).pack(side="right")

        package = self.label(
            frame,
            result["package"]["name"],
            10,
            color=MUTED
        )

        package.configure(wraplength=410)

        package.pack(anchor="w", pady=5)

        size = result["package"]["size"] / (1024 * 1024)

        self.label(
            frame,
            f"Download size: {size:.2f} MiB",
            10,
            color=MUTED
        ).pack(anchor="w", pady=5)

        def remind():

            updated = postpone_update(
                self.settings,
                result["latest"]
            )

            if self.persist_settings(updated):

                window.destroy()

                self.refresh_update_button()

        tk.Button(
            frame,
            text="Download & Verify",
            command=lambda: self.start_verified_download(
                result, window
            ),
            bg=PRIMARY,
            fg=TEXT,
            state=(
                "normal"
                if self.download_job is None
                and not self.update_busy
                and result.get("channel") == "stable"
                else "disabled"
            ),
            relief="flat",
            pady=10
        ).pack(fill="x", pady=(15, 5))

        tk.Button(
            frame,
            text="Download & Update",
            command=lambda: self.start_managed_installation(
                result, window
            ),
            bg=PRIMARY,
            fg=TEXT,
            state=(
                "normal"
                if self.managed_launcher_path() is not None
                and self.download_job is None
                and not self.update_busy
                and result.get("channel") == "stable"
                else "disabled"
            ),
            relief="flat",
            pady=10
        ).pack(fill="x", pady=(15, 5))

        tk.Button(
            frame,
            text="Remind Me Later",
            command=remind,
            bg=PANEL,
            fg=TEXT,
            relief="flat",
            pady=10
        ).pack(fill="x", pady=5)

        tk.Button(
            frame,
            text="Close",
            command=window.destroy,
            bg=PANEL,
            fg=TEXT,
            relief="flat",
            pady=8
        ).pack(fill="x", pady=5)

        hours = self.settings["reminder_hours"]

        self.label(
            frame,
            f"Reminder duration: {hours} hour(s)",
            10,
            color=MUTED
        ).pack(anchor="w", pady=(8, 2))

        note = self.label(
            frame,
            "Installation requires a verified managed launcher.",
            10,
            color=MUTED
        )

        note.configure(wraplength=410)
        note.pack(anchor="w")

        window.protocol("WM_DELETE_WINDOW", window.destroy)

        window.grab_set()

    def select_engine(self):

        selected = filedialog.askopenfilename(
            title="Select Cookie Engine",
            initialdir=str(self.engine_path.parent),
            filetypes=[
                ("All files", "*"),
                ("Windows executable", "*.exe")
            ]
        )

        if selected:
            trusted = messagebox.askyesno(
                "Confirm trusted engine",
                "Version detection will execute the selected file. "
                "Only continue if you trust this Cookie executable."
            )

            if trusted:
                updated = self.settings.copy()
                updated["engine_path"] = str(Path(selected).resolve())

                if self.persist_settings(updated):
                    self.engine_path = Path(selected).resolve()
                    self.refresh_status()

    def persist_settings(self, updated):

        try:
            save_settings(updated)
        except OSError as exc:
            messagebox.showerror(
                "Settings error", str(exc),
                parent=self.root
            )
            return False

        self.settings = updated
        self.refresh_update_button()
        return True

    def open_settings(self):

        window = tk.Toplevel(self.root)
        window.title("Cookie Manager - Advanced Settings")
        window.configure(bg=BG)
        window.minsize(500, 420)
        window.transient(self.root)

        outer = tk.Frame(window, bg=BG)
        outer.pack(fill="both", expand=True, padx=20, pady=16)

        self.label(
            outer, "Cookie Manager Settings",
            20, bold=True
        ).pack(anchor="w", pady=(0, 12))

        notebook = ttk.Notebook(outer)
        notebook.pack(fill="both", expand=True)

        updates = tk.Frame(notebook, bg=BG, padx=14, pady=12)
        installation = tk.Frame(notebook, bg=BG, padx=14, pady=12)
        appearance = tk.Frame(notebook, bg=BG, padx=14, pady=12)

        notebook.add(updates, text="Updates")
        notebook.add(installation, text="Release & Installation")
        notebook.add(appearance, text="Appearance")

        mode = tk.StringVar(value=self.settings["update_mode"])
        channel = tk.StringVar(value=self.settings["release_channel"])
        theme = tk.StringVar(value=self.settings["theme"])

        automatic = tk.BooleanVar(
            value=self.settings["auto_check_updates"]
        )
        popup = tk.BooleanVar(
            value=self.settings["show_update_popup"]
        )
        backup = tk.BooleanVar(
            value=self.settings["keep_previous_version"]
        )
        models = tk.BooleanVar(
            value=self.settings["auto_update_models"]
        )

        durations = {
            "1 hour": 1,
            "12 hours": 12,
            "24 hours": 24,
            "3 days": 72,
            "7 days": 168
        }

        duration_names = {
            value: name for name, value in durations.items()
        }

        reminder = tk.StringVar(
            value=duration_names[self.settings["reminder_hours"]]
        )

        def heading(parent, text):
            self.label(
                parent, text, 12, bold=True
            ).pack(anchor="w", pady=(10, 5))

        def note(parent, text):
            widget = self.label(
                parent, text, 10, color=MUTED
            )
            widget.configure(wraplength=440, justify="left")
            widget.pack(anchor="w", pady=6)

        def radio(parent, text, variable, value, command=None):
            tk.Radiobutton(
                parent,
                text=text,
                variable=variable,
                value=value,
                command=command,
                bg=BG,
                fg=TEXT,
                selectcolor=PANEL,
                activebackground=BG,
                activeforeground=TEXT
            ).pack(anchor="w", pady=2)

        def checkbox(parent, text, variable):
            widget = tk.Checkbutton(
                parent,
                text=text,
                variable=variable,
                bg=BG,
                fg=TEXT,
                selectcolor=PANEL,
                activebackground=BG,
                activeforeground=TEXT
            )
            widget.pack(anchor="w", pady=3)
            return widget

        def sync_mode():
            manual = mode.get() == "manual"

            if manual:
                automatic.set(False)

            startup_check.configure(
                state="disabled" if manual else "normal"
            )

        heading(updates, "Update behavior")

        for value, text in (
            ("notify", "Notify before downloading"),
            ("download", "Auto-download, ask before installing"),
            ("install", "Automatically install when idle"),
            ("manual", "Manual updates only")
        ):
            radio(updates, text, mode, value, sync_mode)

        heading(updates, "Notifications")

        startup_check = checkbox(
            updates, "Check for updates on startup", automatic
        )

        checkbox(updates, "Show update popups", popup)

        heading(updates, "Remind Me Later")

        ttk.Combobox(
            updates,
            textvariable=reminder,
            values=list(durations),
            state="readonly"
        ).pack(fill="x")

        note(updates, "Online update actions are not active in this development build.")

        heading(installation, "Preferred release channel")

        for value, text in (
            ("stable", "Stable - tested releases"),
            ("beta", "Beta - early access"),
            ("experimental", "Experimental - may be unstable")
        ):
            radio(installation, text, channel, value)

        note(
            installation,
            "Beta and experimental release support will be added later."
        )

        heading(installation, "Installation preferences")

        checkbox(
            installation,
            "Keep previous version after successful updates",
            backup
        )

        checkbox(
            installation,
            "Automatically update compatible neural models",
            models
        )

        note(
            installation,
            "Security verification and recovery after failed updates "
            "will always be mandatory."
        )

        heading(appearance, "Application theme")

        for value, text in (
            ("dark", "Dark"),
            ("light", "Light"),
            ("system", "Follow system appearance")
        ):
            radio(appearance, text, theme, value)

        note(
            appearance,
            "Theme changes apply when Cookie Manager restarts. "
            "System mode follows Windows or macOS; "
            "Linux currently uses the dark fallback."
        )

        def restore_defaults():
            mode.set(DEFAULT_SETTINGS["update_mode"])
            channel.set(DEFAULT_SETTINGS["release_channel"])
            theme.set(DEFAULT_SETTINGS["theme"])
            automatic.set(DEFAULT_SETTINGS["auto_check_updates"])
            popup.set(DEFAULT_SETTINGS["show_update_popup"])
            backup.set(DEFAULT_SETTINGS["keep_previous_version"])
            models.set(DEFAULT_SETTINGS["auto_update_models"])
            reminder.set(duration_names[DEFAULT_SETTINGS["reminder_hours"]])
            sync_mode()

        def save():

            if (
                mode.get() == "install"
                and self.settings["update_mode"] != "install"
            ):
                confirmed = messagebox.askyesno(
                    "Enable automatic installation?",
                    "Allow future verified updates to install automatically "
                    "when the engine is idle? You can disable this at any time.",
                    parent=window
                )

                if not confirmed:
                    return

            updated = self.settings.copy()
            updated.update({
                "update_mode": mode.get(),
                "release_channel": channel.get(),
                "theme": theme.get(),
                "auto_check_updates": automatic.get(),
                "show_update_popup": popup.get(),
                "keep_previous_version": backup.get(),
                "auto_update_models": models.get(),
                "reminder_hours": durations[reminder.get()]
            })

            theme_changed = (
                updated["theme"] != self.settings["theme"]
            )

            if self.persist_settings(updated):

                self.channel_label.configure(
                    text=f"Preferred channel: {channel.get().title()}"
                )

                window.destroy()

                if theme_changed:
                    messagebox.showinfo(
                        "Theme updated",
                        "Restart Cookie Manager to apply your new theme.",
                        parent=self.root
                    )

        buttons = tk.Frame(outer, bg=BG)
        buttons.pack(fill="x", pady=(14, 0))

        for text, command, color in (
            ("Save Preferences", save, PRIMARY),
            ("Restore Defaults", restore_defaults, PANEL),
            ("Cancel", window.destroy, PANEL)
        ):
            tk.Button(
                buttons,
                text=text,
                command=command,
                bg=color,
                fg=TEXT,
                relief="flat",
                padx=8,
                pady=8
            ).pack(side="left", expand=True, fill="x", padx=3)

        sync_mode()
        window.grab_set()

    def open_engine_folder(self):

        folder = str(self.engine_path.parent)

        try:
            if sys.platform == "win32":
                os.startfile(folder)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", folder])
            else:
                subprocess.Popen(["xdg-open", folder])

        except OSError as exc:
            messagebox.showerror(
                "Cookie Manager", str(exc)
            )


def default_engine_path():

    if getattr(sys, "frozen", False):
        directory = Path(sys.executable).resolve().parent
    else:
        directory = Path(__file__).resolve().parent

    filename = "Cookie.exe" if sys.platform == "win32" else "Cookie"

    return directory / filename


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--engine",
        default=None
    )

    args = parser.parse_args()

    root = tk.Tk()

    try:
        settings = load_settings()
    except OSError as exc:
        settings = DEFAULT_SETTINGS.copy()
        messagebox.showwarning(
            "Settings error", str(exc), parent=root
        )

    apply_theme(settings["theme"])

    engine = args.engine or str(default_engine_path())

    if args.engine is None and settings["engine_path"]:
        saved_path = Path(settings["engine_path"])

        if saved_path.is_file():
            if saved_path.resolve() == default_engine_path().resolve():
                engine = str(saved_path)
            elif messagebox.askyesno(
                "Confirm trusted engine",
                "Run the previously selected Cookie executable?",
                parent=root
            ):
                engine = str(saved_path)

    CookieManager(root, engine, settings)
    root.mainloop()


if __name__ == "__main__":
    main()
