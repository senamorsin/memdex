"""Publish moderator exclusions without changing the screened index on disk."""

import threading
from copy import copy


class Visibility:
    def __init__(self, engine, achievements=None):
        self.engine = engine
        self.achievements = achievements
        self.base = engine.catalogue
        self.items = self.base.items
        self.aliases = self.base.aliases
        self.model = getattr(engine, "personalizer", None)
        self.lock = threading.RLock()
        self.blocked = frozenset()

    def publish(self, hidden):
        # Build replacements off to the side. Readers may still be iterating the
        # previous catalogue, and a restore must preserve the original tag order.
        with self.lock:
            blocked = frozenset(self.base.unique(hidden))
            if blocked == self.blocked:
                return
            catalogue = self.base
            model = self.model
            if blocked:
                catalogue = copy(self.base)
                catalogue.items = self.items.copy()
                catalogue.groups = self.base.groups.copy()
                catalogue.exclude(blocked)
                if self.model is not None:
                    # Keep the mmap. Zeroing scale also excludes hidden vectors
                    # from a whole-catalogue feed with no explicit filter.
                    model = copy(self.model)
                    model.items = catalogue.items
                    model.aliases = catalogue.aliases
                    model.scale = self.model.scale.copy()
                    model.position = self.model.position.copy()
                    model.topics = self.model.topics.copy()
                    for key in blocked:
                        index = model.position.pop(key, None)
                        if index is not None:
                            model.scale[index] = 0
                        model.topics.subtract(self.model._topics(key))
            self.engine.catalogue = catalogue
            self.engine.personalizer = model
            if self.achievements is not None:
                self.achievements.catalogue = catalogue
            self.blocked = blocked
