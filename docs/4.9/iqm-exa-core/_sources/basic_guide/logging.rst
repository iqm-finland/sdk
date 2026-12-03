.. _logging:

*******
Logging
*******

EXA defines a ``USER`` logging level with numeric value 28, between ``INFO`` and ``WARNING``. Use it for messages
intended for the person running the experiment; it is the default level. ``INFO`` provides progress details useful to
developers and support.

Setting the level
=================

.. code-block:: python

    from exa.core.provider import provider

    provider.init_loggers(default_level="USER", loggers={"exa.experiments": "INFO"})

``default_level`` applies to every configured logger whose level is ``None``, and replaces the value from the
logger configuration file (the ``path`` argument or ``EXA_LOGGERS_CONF_PATH``, see the
:download:`example <loggers.yml.example>`). ``loggers`` is merged over the loggers from the file.
If you use ``provider.init_from_env()``, call ``init_loggers`` after it.

Each call with ``default_level`` or ``loggers`` starts again from the file, so arguments of earlier calls are lost.
Pass everything in one call. Without these arguments, ``init_loggers`` does nothing if it already ran, unless
``force=True``.

Python warnings are logged under ``py.warnings`` at ``WARNING`` level. Its level cannot be configured.

Logging at the USER level
=========================

.. code-block:: python

    from exa.common.logger import USER

    logger.log(USER, "Executing %s", sequence)

Import ``USER`` rather than writing 28, since the number can move, see below.

.. _logging_level_clashes:

Clashes with other libraries
============================

Python keeps one name per level number, so another library can collide with ``USER``:

- Level 28 already named when EXA is imported: ``USER`` moves to the highest free number from 27 down to 21, and a
  :class:`UserWarning` names the number. Everything else works as before.
- Level 28 renamed after EXA is imported: ``init_loggers`` warns and continues. Messages at 28 show the other
  library's name.
- The name ``USER`` already used for another number, or 21 to 28 all taken: importing EXA warns, and
  ``init_loggers`` raises a ``RuntimeError``.
