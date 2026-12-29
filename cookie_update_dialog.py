"""Cookie Manager update progress dialog."""

from cookie_update_job import UpdateJob


def show_progress_dialog(parent, work):

    import tkinter as tk

    from tkinter import ttk

    job = UpdateJob(work)

    window = tk.Toplevel(parent)

    window.title("Cookie Engine Update")
    window.geometry("470x340")
    window.resizable(False, False)
    window.configure(bg="#111827")

    window.transient(parent)

    panel = tk.Frame(
        window,
        bg="#111827",
        padx=26,
        pady=24
    )

    panel.pack(fill="both", expand=True)

    def label(text, size=11, color="#F9FAFB"):

        widget = tk.Label(
            panel,
            text=text,
            font=("Segoe UI", size),
            fg=color,
            bg="#111827",
            wraplength=410,
            justify="center"
        )

        widget.pack(pady=6)

        return widget

    label("Updating Cookie Engine", 19)

    status = label(
        "Authenticating release...",
        11,
        "#93C5FD"
    )

    progress = ttk.Progressbar(
        panel,
        mode="determinate",
        maximum=100
    )

    progress.pack(
        fill="x",
        pady=(22, 8)
    )

    details = label(
        "Preparing update...",
        10,
        "#9CA3AF"
    )

    def request_cancel():

        snapshot = job.snapshot()

        if snapshot.status in (
            "success", "failed", "cancelled"
        ):

            window.destroy()
            return

        if job.cancel():

            status.configure(
                text="Cancellation requested...",
                fg="#FBBF24"
            )

            button.configure(state="disabled")

    button = tk.Button(
        panel,
        text="Cancel",
        command=request_cancel,
        font=("Segoe UI", 11),
        bg="#374151",
        fg="white",
        activebackground="#4B5563",
        activeforeground="white",
        relief="flat",
        padx=30,
        pady=8
    )

    button.pack(pady=15)

    window.protocol(
        "WM_DELETE_WINDOW",
        request_cancel
    )

    def poll():

        snapshot = job.snapshot()

        if snapshot.total:

            percent = (
                snapshot.downloaded
                / snapshot.total
                * 100
            )

            progress["value"] = percent

            details.configure(
                text=(
                    f"{snapshot.downloaded / 1048576:.2f}"
                    f" / {snapshot.total / 1048576:.2f} MiB"
                    f"  ({percent:.1f}%)"
                )
            )

        if snapshot.status == "running":

            if snapshot.cancellation_requested:

                status.configure(
                    text="Cancellation requested...",
                    fg="#FBBF24"
                )

            elif snapshot.total == 0:

                status.configure(
                    text="Authenticating release..."
                )

            elif snapshot.downloaded < snapshot.total:

                status.configure(
                    text="Downloading engine package..."
                )

            else:

                status.configure(
                    text="Download complete. Finishing checks..."
                )

            window.after(100, poll)

            return

        if snapshot.status == "success":

            progress["value"] = 100

            status.configure(
                text="Operation completed successfully.",
                fg="#4ADE80"
            )

        elif snapshot.status == "cancelled":

            status.configure(
                text="Update cancelled.",
                fg="#FBBF24"
            )

        else:

            status.configure(
                text="Update failed.",
                fg="#F87171"
            )

            details.configure(
                text=snapshot.error
            )

        button.configure(
            text="Close",
            state="normal"
        )

    window.grab_set()

    job.start()

    window.after(100, poll)

    return window, job
