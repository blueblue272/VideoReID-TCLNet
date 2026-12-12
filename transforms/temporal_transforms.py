import random


class TemporalRestrictedCrop(object):

    def __init__(self, size=4, **kwargs):
        self.size = size

    def __call__(self, frame_indices):
        """
        Args:
            frame_indices (list): frame indices to be cropped.
        Returns:
            list: Cropped frame indices.
        """
        frame_indices = list(frame_indices)

        while len(frame_indices) < self.size:
            frame_indices.append(frame_indices[-1])

        out = []
        block_size = len(frame_indices)//self.size
        for i in range(self.size - 1):
            index = i*block_size + random.randint(0, block_size-1)
            out.append(frame_indices[index])

        index = (self.size-1)*block_size + random.randint(0, len(frame_indices)-(self.size-1)*block_size-1)
        out.append(frame_indices[index])

        return out


class TemporalRestrictedBeginCrop(object):

    def __init__(self, size=4):
        self.size = size

    def __call__(self, frame_indices):
        """
        Args:
            frame_indices (list): frame indices to be cropped.
        Returns:
            list: Cropped frame indices.
        """
        frame_indices = list(frame_indices)

        while len(frame_indices) < self.size:
            frame_indices.append(frame_indices[-1])

        out = []
        block_size = len(frame_indices)//self.size
        for i in range(self.size):
            index = i*block_size
            out.append(frame_indices[index])
        out.sort()

        return out
