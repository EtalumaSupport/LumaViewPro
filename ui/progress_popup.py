# Copyright (c) 2023-2026 Etaluma, Inc. MIT License. See LICENSE file.

import functools
import threading

from kivy.properties import Property
from kivy.uix.popup import Popup
from kivy.lang import Builder

from _lumascope.lvp_logger import logger
from _lumascope.modules import gui_logger
from _lumascope.modules.scope_session import ScopeSession


class _PopupProxy:
    """Thread-safe proxy for CustomPopup.

    A property write is a state posted to the UI thread (``post_state_to_ui``,
    keyed by popup and attribute), so a held-up UI thread keeps one write per
    attribute, the newest; ``open``, ``show_outcome`` and ``dismiss`` are events,
    so a write posted after a ``dismiss`` runs after it. Callers can use
    ``proxy.text = ...``, ``proxy.progress = ...``, etc. from any thread without
    violating Kivy's single-thread-UI rule.
    """

    _PROXIED_ATTRS = frozenset({'text', 'progress', 'title', 'auto_dismiss'})

    def __init__(self, popup):
        object.__setattr__(self, '_popup', popup)

    def __setattr__(self, name, value):
        if name in _PopupProxy._PROXIED_ATTRS:
            popup = self._popup
            ScopeSession.post_state_to_ui(
                (popup, name), lambda n=name, v=value: setattr(popup, n, v)
            )
        else:
            object.__setattr__(self, name, value)

    def __getattr__(self, name):
        return getattr(self._popup, name)

    def dismiss(self, *args, **kwargs):
        ScopeSession.post_to_ui(lambda: self._popup.dismiss(*args, **kwargs))

    def show_outcome(self, message):
        ScopeSession.post_to_ui(lambda: self._popup.show_outcome(message))

    def open(self, *args, **kwargs):
        ScopeSession.post_to_ui(lambda: self._popup.open(*args, **kwargs))


class _HostWidgetProxy:
    """Thread-safe proxy for the host widget passed to a `@show_popup`-
    decorated method.

    A `@show_popup` method runs on a daemon Thread (see `show_popup`
    below). The decorated body writes attributes on its host widget --
    if any of those attributes are Kivy properties (BooleanProperty,
    StringProperty, NumericProperty, ObjectProperty, ...), Kivy's
    property-write path runs the bound-event dispatch on the writing
    thread. A bg-thread dispatch into a popup.dismiss / widget mutation
    callback can corrupt the Kivy property graph mid-update.

    Solution: intercept attribute writes on the host. If the attribute
    is a Kivy property (class-level Property descriptor), post the
    write as a state (`post_state_to_ui`, keyed by host and attribute)
    so the dispatch happens on the UI thread. Non-property attributes pass through directly --
    callers are responsible for thread-safety on plain Python state.
    """

    def __init__(self, host):
        object.__setattr__(self, '_host', host)

    def __setattr__(self, name, value):
        host = self._host
        descriptor = getattr(type(host), name, None)
        if isinstance(descriptor, Property):
            ScopeSession.post_state_to_ui((host, name), lambda n=name, v=value: setattr(host, n, v))
        else:
            setattr(host, name, value)

    def __getattr__(self, name):
        return getattr(self._host, name)


def show_popup(function):
    # wraps keeps the method's own name and exposes the undecorated body as
    # __wrapped__, so a test can run a button's body without a popup thread.
    @functools.wraps(function)
    def wrap(app, *args, **kwargs):
        popup = CustomPopup()  # Instantiate CustomPopup (could add some kwargs if you wish)
        app.done = False  # Reset the app.done BooleanProperty (main thread; no proxy)
        app.bind(done=popup.dismiss)  # When app.done is set to True, then popup.dismiss is fired
        # Progress popups are a separate path from notification_center, so log
        # open/dismiss here -- otherwise a long-running (or hung) operation behind
        # one of these popups leaves no trace in the log.
        logger.info(f'[Popup    ] progress popup opened for {function.__name__}')
        popup.bind(
            on_dismiss=lambda *_: logger.info(
                f'[Popup    ] progress popup dismissed for {function.__name__}'
            )
        )
        popup.open()  # Show popup
        proxy = _PopupProxy(popup)  # Thread-safe proxy for background use
        # Wrap the host so bg-thread Kivy property writes inside the
        # decorated function get marshalled to the UI thread.
        host_proxy = _HostWidgetProxy(app)
        t = threading.Thread(
            target=function, args=[host_proxy, proxy, *args], kwargs=kwargs, daemon=True
        )
        t.start()  # Start thread
        return t

    return wrap


class CustomPopup(Popup):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # The record follows the popup's time on the screen: its title and
        # the first words shown under it are recorded as they arrive while it
        # is open. The words that follow under one title are its progress;
        # the words show_outcome puts up are the build's outcome, a stage of
        # their own.
        self._showing_outcome = False
        self.bind(
            title=self._record_title, text=self._record_words, _is_open=self._record_on_screen
        )

    def _record_on_screen(self, _popup, is_open: bool) -> None:
        # One popup's title and words compare equal to the last popup's, so
        # an opening states its own start (a title given at construction is
        # set before the bindings exist) and a leaving states the screen
        # cleared, or a second opening under one title records nothing. A
        # popup opened untitled is named by its body, recorded as it arrives.
        if is_open:
            if self.title:
                gui_logger.display('PROGRESS_POPUP', self.title)
        else:
            gui_logger.display('PROGRESS_POPUP', None)
            gui_logger.display('PROGRESS_POPUP_WORDS', None)

    def _record_title(self, _popup, title: str) -> None:
        if self._is_open:
            gui_logger.display('PROGRESS_POPUP', title or None)

    def _record_words(self, _popup, text: str) -> None:
        # A cancelled build goes on writing to its popup after it has left
        # the screen; those words were never shown.
        if text and self._is_open:
            stage = f'{self.title} | done' if self._showing_outcome else self.title
            gui_logger.display('PROGRESS_POPUP_WORDS', f'{self.title} | {text}', stage=stage)

    def show_outcome(self, message: str) -> None:
        """Show the build's words for what it made, recorded as its outcome.

        Progress under one title is recorded once, so an outcome written as
        one more text would go unrecorded after any progress words; this
        popup records its words in one place, and this names the stage.
        """
        self._showing_outcome = True
        self.text = message

    def cancel(self):
        """User-initiated escape from a progress popup. The background operation
        runs on a daemon thread and cannot be force-killed, but dismissing the
        popup unblocks the UI -- the way out when a long post-processing op
        stalls. Any later result the thread posts to this popup is a harmless
        no-op once it is dismissed."""
        logger.info('[Popup    ] progress popup canceled by user')
        gui_logger.popup_response(self.title, 'CANCEL')
        self.dismiss()


kv = Builder.load_string(
    """
<CustomPopup>:
    size_hint: .6, .3
    auto_dismiss: False
    progress: 0
    text: ''
    title: ''

    BoxLayout:
        orientation: 'vertical'

        Label:
            text: root.text
            size_hint: 1, 0.6
            # Without an explicit text_size a Kivy Label does not wrap, and
            # these carry whole sentences from the post-processor -- a refusal
            # explaining itself runs past twice the width of the status lines
            # this popup was built for, and ran off the edge unread.
            text_size: self.width, None
            halign: 'center'
            valign: 'middle'

        ProgressBar:
            value: root.progress
            size_hint: 1, 0.2

        Button:
            text: 'Cancel'
            size_hint: 1, 0.2
            on_release: root.cancel()
"""
)
