import logging
import sys

from metadrive.utils import random_string


class Nameable:
    """
    Instance of this class will have a special name
    """
    def __init__(self, name=None):
        # ID for object
        self.name = random_string() if name is None else name
        self.id = self.name  # name = id

    @property
    def class_name(self):
        return self.__class__.__name__

    def __del__(self, _is_finalizing=sys.is_finalizing):
        try:
            description = str(self)
        except AttributeError:
            return

        # `__del__` may run during interpreter shutdown, when module globals like
        # `logging.debug` are already cleared. Destruction logging is not safe then.
        if _is_finalizing():
            return

        logging.debug("{} is destroyed".format(description))

    def __repr__(self):
        return "{}".format(str(self))

    def __str__(self):
        return "{}, ID:{}".format(self.class_name, self.name)

    def rename(self, new_name):
        self.name = new_name
        self.id = self.name
